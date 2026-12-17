//! Zero-Retention Summary Receipts (`noldor-cnsa2-summary-v1`), SHA-384 Merkle Trees &
//! Inclusion Proofs, Client-Held `AES-256-GCM` Encrypted Audit Archives (`audit.enc` / `audit.key`),
//! and Selective Turn Reveal (`noldor-reveal-v1`).
//!
//! Enables verifiable, zero-retention session attestation where the Verifier signs only a compact
//! [`NoldorSummaryReceipt`] containing cryptographic commitments (including a domain-separated
//! SHA-384 Merkle root over all attested turns), while the Prover retains an optional locally
//! encrypted [`LocalAuditArchive`] (`AES-256-GCM` + bounded `zstd`, `0o600` key/ciphertext files)
//! and can later selectively disclose individual turns with Merkle inclusion proofs via
//! [`reveal_turns_from_archive`] and [`verify_revealed_turns`].

#[cfg(unix)]
use std::collections::VecDeque;
#[cfg(unix)]
use std::ffi::CString;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};

use aes_gcm::aead::{Aead as _, KeyInit as _, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use anyhow::{Context as _, Result, anyhow, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256, Sha384};
use subtle::ConstantTimeEq as _;
use zeroize::{Zeroize as _, Zeroizing};

use crate::http::zstd_decode_bounded;
use crate::pq::{PqDualKeypair, PqDualSignature, PqDualVerifyingKey};
use crate::protocol::{base64_decode, base64_encode};
use crate::tls13::sha384_bytes;

// ============================================================================
// 1. Protocol Constants & Domain Separators
// ============================================================================

/// Protocol identifier embedded in [`NoldorSummaryReceipt::protocol`].
pub const SUMMARY_RECEIPT_PROTOCOL: &str = "noldor-cnsa2-summary-v1";

/// Signing domain separator prepended to canonical JSON before Dual-PQ signing.
///
/// Strictly distinct from single-turn `NoldorReceipt`'s signing input (raw JSON starting with
/// `b'{'`) so single-turn and summary receipts can NEVER cross-verify.
pub const SUMMARY_RECEIPT_SIG_DOMAIN: &[u8] = b"noldor-cnsa2-summary-v1\0";

/// Protocol identifier embedded in [`RevealedTurnsBundle::protocol`].
pub const REVEAL_BUNDLE_PROTOCOL: &str = "noldor-reveal-v1";

/// Current schema version for [`LocalAuditArchive`].
pub const LOCAL_AUDIT_ARCHIVE_VERSION: u32 = 1;

/// RFC 6962-style leaf domain separator (`0x00` prefix) for SHA-384 turn leaves.
const MERKLE_LEAF_DOMAIN: &[u8] = b"\x00noldor/turn-leaf/v1\0";

/// RFC 6962-style internal node domain separator (`0x01` prefix) for SHA-384 Merkle nodes.
const MERKLE_NODE_DOMAIN: &[u8] = b"\x01noldor/turn-node/v1\0";

/// Domain separator for an empty Merkle tree root (`leaves.is_empty()`).
const EMPTY_MERKLE_DOMAIN: &[u8] = b"noldor/empty-merkle/v1";

/// Additional Authenticated Data bound into `AES-256-GCM` for encrypted local audit archives.
const AUDIT_ENC_AAD: &[u8] = b"noldor-audit-enc-v1";

/// 8-byte file magic prefix for `audit.enc` (`AUDIT_ENC_MAGIC || nonce_12B || ct_and_tag`).
const AUDIT_ENC_MAGIC: &[u8; 8] = b"NLDRAUD1";

/// AES-256-GCM nonce length in bytes (96 bits).
const AES_GCM_NONCE_LEN: usize = 12;

/// AES-256-GCM authentication tag length in bytes (128 bits).
const AES_GCM_TAG_LEN: usize = 16;

/// [R7-N-M9] Maximum permitted serialized JSON plaintext size for a [`LocalAuditArchive`] (128 MiB),
/// shared across turn accumulation, streaming capped archive serialization, and bounded zstd
/// decompression.
pub const MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES: usize = 128 << 20;

/// Maximum bounded zstd decompressed size for an encrypted [`LocalAuditArchive`] (128 MiB).
const MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES: usize = MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES;

/// Maximum permitted ciphertext byte length for an encrypted `audit.enc` file (129 MiB).
pub const MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES: usize =
    MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES + (1 << 20);

/// Domain separator for the close-time fast-body audit acknowledgment MAC (`SHA-384`).
pub const CLOSE_AUDIT_ACK_DOMAIN: &[u8] = b"noldor-v1-close-audit-ack\0";

/// [R7-N-H1] Body-integrity provenance mode indicating that EVERY request/response body and control
/// frame in the session passed Verifier-enforced preventive QS-1 body ZK
/// (`strict_body_zk_all_turns == Some(true)`).
pub const BODY_INTEGRITY_MODE_PREVENTIVE_ZK: &str = "preventive-zk";

/// [R7-N-H1] Body-integrity provenance mode indicating a fast-body close-time `Z`-disclosure
/// session where the Relay acknowledged the close-time audit MAC
/// (`strict_body_zk_all_turns == Some(false)`), explicitly distinguished from Verifier-enforced
/// preventive body ZK.
pub const BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT: &str = "relay-attested-close-audit";

/// Maximum permitted number of turns in a summary receipt / [`RevealedTurnsBundle`] (anti-DoS cap
/// enforced during deserialization before allocating large turn vectors).
pub const MAX_SUMMARY_TURNS: usize = 16_384;

/// Maximum permitted Merkle inclusion proof depth (supports up to `2^32` leaves; enforced during
/// deserialization before allocating proof step vectors).
pub const MAX_MERKLE_PROOF_STEPS: usize = 32;

/// Maximum permitted serialized byte length for short protocol identifiers during deserialization.
const MAX_PROTOCOL_FIELD_LEN: usize = 64;

/// Maximum permitted serialized byte length for canonical SHA-384 hex digest strings during
/// deserialization (canonical lowercase SHA-384 is 96 chars; 128 allows clean error reporting).
const MAX_HEX_DIGEST_FIELD_LEN: usize = 128;

/// [R7-N-M8] Shared maximum permitted byte length for [`TurnLeafRecord::request_line`] (16 KiB,
/// aligned with the accepted 16 KiB HTTP request head limit `MAX_RECORD0_PLAINTEXT_BYTES` so
/// producers and deserializers enforce the exact same bound).
pub const MAX_LEAF_REQUEST_LINE_BYTES: usize = 16_384;

/// Maximum permitted serialized byte length for [`TurnLeafRecord::canonical_model`] during deserialization.
const MAX_CANONICAL_MODEL_FIELD_LEN: usize = 256;

/// Maximum permitted serialized byte length for [`TurnLeafRecord::reasoning_effort`] during deserialization.
const MAX_REASONING_EFFORT_FIELD_LEN: usize = 64;

/// [R8-NS-L13] Unified maximum permitted byte length for a Noldor `task_id` (aligned across live
/// protocol handling and offline [`NoldorSummaryReceipt`] verification).
pub const MAX_TASK_ID_BYTES: usize = 128;

/// Maximum bounded zstd decompressed size for a single turn's request or response body (64 MiB).
const MAX_TURN_BODY_DECOMPRESSED_BYTES: usize = 64 << 20;

/// Exact maximum base64 byte length encoding [`MAX_TURN_BODY_DECOMPRESSED_BYTES`].
const MAX_TURN_BODY_B64_BYTES: usize = MAX_TURN_BODY_DECOMPRESSED_BYTES.div_ceil(3) * 4;

/// Maximum permitted compressed zstd byte length for a single turn body stored in a [`LocalAuditArchive`].
const MAX_TURN_BODY_ZSTD_BYTES: usize = MAX_TURN_BODY_DECOMPRESSED_BYTES + (1 << 20);

/// Maximum cumulative decompressed request + response body bytes across all turns in a single
/// [`RevealedTurnsBundle`] (128 MiB).
const MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES: usize = 128 << 20;

/// Maximum permitted serialized JSON byte size for an exported [`RevealedTurnsBundle`] (200 MiB),
/// aligned with the offline verifier's bounded file reader cap.
pub const MAX_REVEALED_BUNDLE_SERIALIZED_BYTES: usize = 200 * 1024 * 1024;

/// [R7-N-M7] Maximum cumulative encoded string bytes retained across all turns in a single
/// [`RevealedTurnsBundle`] during deserialization (aligned with the 200 MiB serialized cap so
/// every valid exported bundle fits while capping retained string memory before allocation).
const MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES: usize = MAX_REVEALED_BUNDLE_SERIALIZED_BYTES;

/// Maximum allowed file size when reading an `audit.key` hex file (1 KiB).
const MAX_AUDIT_KEY_FILE_BYTES: usize = 1024;

/// Maximum allowed file size when reading a `.{stem}.gen.json` bundle generation manifest (16 KiB).
const MAX_BUNDLE_GEN_MANIFEST_BYTES: usize = 16 * 1024;

/// [R10-NS-M3] Shared maximum allowed file size for a serialized summary receipt (4 MiB),
/// enforced uniformly across atomic bundle publication, verified summary/bundle readers, and
/// offline CLI consumers (`verify`, `reveal`).
pub const MAX_SUMMARY_RECEIPT_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum allowed file size when streaming-verifying `summary.receipt.json` inside a generation dir (4 MiB).
const MAX_GEN_SUMMARY_FILE_BYTES: usize = MAX_SUMMARY_RECEIPT_FILE_BYTES;

/// Current schema version for `.{stem}.gen.json` atomic bundle generation manifests.
const BUNDLE_GEN_MANIFEST_VERSION: u32 = 1;

/// Fixed file names stored inside each immutable `.<stem>.gen-<pid>-<nonce>/` generation directory.
const GEN_SUMMARY_FILENAME: &str = "summary.receipt.json";
const GEN_ENC_FILENAME: &str = "audit.enc";
const GEN_KEY_FILENAME: &str = "audit.key";

/// [R11-NS-M8] Current schema version for `.{enc_name}.tx.json` standalone audit rotation
/// transaction markers.
const STANDALONE_AUDIT_TX_VERSION: u32 = 1;

/// [R11-NS-M8] Maximum allowed file size when reading a `.{enc_name}.tx.json` transaction marker
/// (16 KiB).
const MAX_STANDALONE_AUDIT_TX_BYTES: usize = 16 * 1024;

/// [R11-NS-H3/M4] Fails closed with [`io::ErrorKind::Unsupported`] on non-Unix platforms where
/// owner-only private ACL enforcement and durable atomic directory replacement are not implemented.
#[cfg_attr(unix, allow(dead_code))]
fn unsupported_non_unix_private_write_err(path: &Path, op: &str) -> anyhow::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "refusing to {op} at {} on non-Unix platform without Unix owner-only private ACLs \
             and durable atomic commit support",
            path.display()
        ),
    )
    .into()
}

/// [R14] Validates macOS `statfs` mount flags and filesystem type: requires `MNT_LOCAL`
/// (`0x1000`), forbids `MNT_IGNORE_OWNERSHIP` (`0x0020_0000` / `noowners`), and allows only local
/// POSIX-enforcing macOS filesystems (`apfs`, `hfs`, `ufs`, `tmpfs`, `zfs`), rejecting network,
/// FUSE, and non-POSIX filesystems (FAT/exFAT/NTFS/SMB/NFS/WebDAV/FUSE/etc.).
#[cfg(any(target_os = "macos", test))]
fn macos_mount_enforces_posix_permissions(
    f_flags: u32,
    fstype: &str,
) -> std::result::Result<(), &'static str> {
    const MACOS_MNT_LOCAL: u32 = 0x0000_1000;
    const MACOS_MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;
    if (f_flags & MACOS_MNT_LOCAL) == 0 {
        return Err("non-local mount (MNT_LOCAL not set)");
    }
    if (f_flags & MACOS_MNT_IGNORE_OWNERSHIP) != 0 {
        return Err("mount ignores ownership/permissions (MNT_IGNORE_OWNERSHIP set)");
    }
    let lower = fstype.to_ascii_lowercase();
    if !matches!(lower.as_str(), "apfs" | "hfs" | "ufs" | "tmpfs" | "zfs") {
        return Err("non-POSIX or unsupported macOS filesystem type");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_macos_mount_enforces_posix_permissions_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
) -> Result<()> {
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open fd and `sfs` is writable memory.
    if unsafe { libc::fstatfs(fd, &mut sfs) } != 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to fstatfs {label} at {}",
                display_path.display()
            )
        });
    }
    let fstype_bytes: Vec<u8> = sfs
        .f_fstypename
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    let fstype = std::str::from_utf8(&fstype_bytes).unwrap_or("");
    if let Err(reason) = macos_mount_enforces_posix_permissions(sfs.f_flags, fstype) {
        bail!(
            "refusing {label} at {} on untrusted macOS mount ({reason}; fstype={fstype:?}, f_flags=0x{:x})",
            display_path.display(),
            sfs.f_flags
        );
    }
    Ok(())
}

/// [R11-NS-H3 + R12-NS-H2 + R12-NS-M8 + R14-H3] On macOS, inspects `ACL_TYPE_EXTENDED` (`0x100`)
/// on an open file/directory descriptor via `acl_get_fd_np`.
/// - When `allow_ancestor_read_only` is `false`, returns `Ok(true)` if ANY extended ACL entry is
///   present.
/// - When `allow_ancestor_read_only` is `true` (used strictly for traversed ancestor directories
///   such as `/Users/<user>` with `group:everyone deny delete`), tolerates pure `ACL_EXTENDED_DENY`
///   and read-only `ACL_EXTENDED_ALLOW` entries while failing closed on ANY write-granting or
///   unrecognized ACE!
#[cfg(target_os = "macos")]
fn fd_has_extended_acl_macos(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    allow_ancestor_read_only: bool,
) -> Result<bool> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    const ACL_FIRST_ENTRY: libc::c_int = 0;
    const ACL_NEXT_ENTRY: libc::c_int = -1;
    const ACL_EXTENDED_ALLOW: libc::c_uint = 1;
    const ACL_EXTENDED_DENY: libc::c_uint = 2;
    const ACL_READ_ONLY_PERMS_MASK: u64 =
        (1 << 1) | (1 << 3) | (1 << 7) | (1 << 9) | (1 << 11) | (1 << 20);

    type AclT = *mut libc::c_void;
    type AclEntryT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, acl_type: libc::c_int) -> AclT;
        fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
        fn acl_get_entry(
            acl: AclT,
            entry_id: libc::c_int,
            entry_p: *mut AclEntryT,
        ) -> libc::c_int;
        fn acl_get_tag_type(entry_d: AclEntryT, tag_type_p: *mut libc::c_uint) -> libc::c_int;
        fn acl_get_permset_mask_np(entry_d: AclEntryT, mask_p: *mut u64) -> libc::c_int;
    }

    // SAFETY: `fd` is a valid open file descriptor.
    let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let err = io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENOENT | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(false);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to inspect extended ACL on {label} at {}",
                display_path.display()
            )
        });
    }
    let mut entry: AclEntryT = std::ptr::null_mut();
    let mut entry_id = ACL_FIRST_ENTRY;
    let mut unsafe_found = false;
    let mut inspect_err: Option<anyhow::Error> = None;
    loop {
        // SAFETY: `acl` is a non-null `acl_t` returned by `acl_get_fd_np`; freed below.
        let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
        if rc == -1 {
            break;
        }
        if rc != 0 {
            inspect_err = Some(anyhow!(
                "unexpected macOS acl_get_entry return value {rc} on {label} at {}",
                display_path.display()
            ));
            break;
        }
        if !allow_ancestor_read_only {
            unsafe_found = true;
            break;
        }
        let mut tag: libc::c_uint = 0;
        // SAFETY: `entry` was returned by `acl_get_entry` and `tag` is valid writable memory.
        if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 {
            inspect_err = Some(anyhow!(io::Error::last_os_error()).context(format!(
                "failed to inspect macOS ACL entry tag on {label} at {}",
                display_path.display()
            )));
            break;
        }
        if tag == ACL_EXTENDED_DENY {
            entry_id = ACL_NEXT_ENTRY;
            continue;
        }
        if tag == ACL_EXTENDED_ALLOW {
            let mut perm_mask: u64 = 0;
            // SAFETY: `entry` was returned by `acl_get_entry` and `perm_mask` is writable.
            if unsafe { acl_get_permset_mask_np(entry, &mut perm_mask) } != 0 {
                inspect_err = Some(anyhow!(io::Error::last_os_error()).context(format!(
                    "failed to inspect macOS ACL permission mask on {label} at {}",
                    display_path.display()
                )));
                break;
            }
            if (perm_mask & !ACL_READ_ONLY_PERMS_MASK) != 0 {
                unsafe_found = true;
                break;
            }
            entry_id = ACL_NEXT_ENTRY;
            continue;
        }
        // Fail closed on any unrecognized macOS ACL tag.
        unsafe_found = true;
        break;
    }
    // SAFETY: `acl` was returned by `acl_get_fd_np`.
    unsafe {
        acl_free(acl);
    }
    if let Some(err) = inspect_err {
        return Err(err);
    }
    Ok(unsafe_found)
}

/// [R12-NS-H2 + R12-NS-M8 + R14] Rejects untrusted macOS mounts and any unsafe extended ACL on an
/// open macOS descriptor.
#[cfg(target_os = "macos")]
fn verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> Result<()> {
    verify_macos_mount_enforces_posix_permissions_on_fd(fd, display_path, label)?;
    if fd_has_extended_acl_macos(fd, display_path, label, false)? {
        bail!(
            "refusing unsafe extended ACL on {label} at {}",
            display_path.display()
        );
    }
    Ok(())
}

/// [R14-H3] Rejects untrusted macOS mounts and write-granting extended ACLs on strict ancestor
/// directories while tolerating non-granting DENY/read-only ACEs (e.g. `/Users/<user>`).
#[cfg(target_os = "macos")]
fn verify_no_unsafe_ancestor_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
) -> Result<()> {
    verify_macos_mount_enforces_posix_permissions_on_fd(fd, display_path, label)?;
    if fd_has_extended_acl_macos(fd, display_path, label, true)? {
        bail!(
            "refusing unsafe write-granting extended ACL on {label} at {}",
            display_path.display()
        );
    }
    Ok(())
}

/// [R11-NS-H3 + R12-NS-H2 + R14] On macOS, verifies mount trust and strips any inherited extended
/// ACL (`ACL_TYPE_EXTENDED`) from a newly created private file/directory descriptor BEFORE secret
/// material is written, re-verifying no extended ACL entries remain.
#[cfg(target_os = "macos")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> Result<()> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    type AclT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_set_fd_np(fd: libc::c_int, acl: AclT, acl_type: libc::c_int) -> libc::c_int;
        fn acl_init(count: libc::c_int) -> AclT;
        fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
    }

    verify_macos_mount_enforces_posix_permissions_on_fd(fd, display_path, label)?;
    if !fd_has_extended_acl_macos(fd, display_path, label, false)? {
        return Ok(());
    }

    // SAFETY: `acl_init(0)` allocates an empty ACL object freed unconditionally below.
    let empty_acl = unsafe { acl_init(0) };
    if empty_acl.is_null() {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to allocate empty extended ACL for {label} at {}",
                display_path.display()
            )
        });
    }
    // SAFETY: `fd` is a valid open file descriptor and `empty_acl` is a valid `acl_t`.
    let set_rc = unsafe { acl_set_fd_np(fd, empty_acl, ACL_TYPE_EXTENDED) };
    let set_err = if set_rc != 0 {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    // SAFETY: `empty_acl` was returned by `acl_init(0)`.
    unsafe {
        acl_free(empty_acl);
    }
    if let Some(err) = set_err {
        return Err(err).with_context(|| {
            format!(
                "failed to clear inherited extended ACL on {label} at {}",
                display_path.display()
            )
        });
    }

    verify_no_unsafe_acl_on_fd(fd, display_path, label, is_dir).with_context(|| {
        format!(
            "refusing to write {label} at {}: inherited extended ACL could not be cleared",
            display_path.display()
        )
    })
}

/// [R14] Strict Linux `statfs::f_type` allowlist of local POSIX-enforcing filesystems whose
/// ownership, mode bits, and POSIX ACL xattrs are reliably enforced by the kernel. Rejects
/// FUSE/SSHFS, NFS, CIFS/SMB, VFAT, exFAT, NTFS, 9p, and all unknown filesystems (fail-closed).
#[cfg(any(target_os = "linux", test))]
fn linux_fs_type_is_trusted_local_posix(f_type: i64) -> bool {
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

    let raw = f_type as u64;
    let magic = if (raw >> 32) == 0xFFFF_FFFF {
        raw & 0xFFFF_FFFF
    } else {
        raw
    };
    matches!(
        magic,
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

#[cfg(test)]
fn linux_fs_type_uses_uninspected_remote_acls(f_type: i64) -> bool {
    !linux_fs_type_is_trusted_local_posix(f_type)
}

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

#[cfg(any(target_os = "linux", test))]
fn linux_fs_flags_indicate_casefold(flags: u32) -> bool {
    const FS_CASEFOLD_FL: u32 = 0x4000_0000;
    (flags & FS_CASEFOLD_FL) != 0
}

/// [R15-M10] OpenZFS on Linux controls case-sensitivity via dataset property
/// (`casesensitivity=sensitive|insensitive|mixed`), which is NOT exposed through Linux
/// `FS_IOC_GETFLAGS` (`FS_CASEFOLD_FL`). Never assume ZFS is case-sensitive solely from the
/// absence of `FS_CASEFOLD_FL`.
#[cfg(any(target_os = "linux", test))]
fn linux_fs_type_may_be_case_insensitive_without_casefold_flag(f_type: i64) -> bool {
    const ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
    let raw = f_type as u64;
    let magic = if (raw >> 32) == 0xFFFF_FFFF {
        raw & 0xFFFF_FFFF
    } else {
        raw
    };
    magic == ZFS_SUPER_MAGIC
}

/// [R15-M10] Determines whether a Linux directory may be treated as case-sensitive given its
/// `statfs::f_type`, `FS_IOC_GETFLAGS`, and optional read-only live directory probe result.
/// Fails conservatively to `false` (potentially case-insensitive) on `FS_CASEFOLD_FL`, missing
/// `statfs` metadata, or Linux ZFS whenever case-sensitivity is not affirmatively proven.
#[cfg(any(target_os = "linux", test))]
fn linux_dir_is_case_sensitive_from_metadata(
    f_type: Option<i64>,
    fs_ioc_flags: Option<u32>,
    live_probe_case_sensitive: Option<bool>,
) -> bool {
    if fs_ioc_flags.is_some_and(linux_fs_flags_indicate_casefold) {
        return false;
    }
    let Some(ft) = f_type else {
        return false;
    };
    if linux_fs_type_may_be_case_insensitive_without_casefold_flag(ft) {
        return live_probe_case_sensitive.unwrap_or(false);
    }
    true
}

/// [R15-M10] Non-mutating live directory case-sensitivity probe for Linux filesystems whose case
/// semantics are not exposed via `FS_CASEFOLD_FL` (specifically OpenZFS). Scans up to 64 existing
/// directory entries looking for one containing an ASCII letter, flips the case of one ASCII
/// letter, and probes via `fstatat(..., AT_SYMLINK_NOFOLLOW)`:
/// - Returns `Some(true)` ONLY if the toggled spelling returns `ENOENT` while the original still
///   exists, OR resolves to a distinct `(dev, ino)` inode.
/// - Returns `Some(false)` if the toggled spelling resolves to the exact same `(dev, ino)` inode.
/// - Returns `None` if the directory has no ASCII-letter entries or probing fails (causing callers
///   to fail conservatively to case-insensitive).
#[cfg(all(unix, any(target_os = "linux", test)))]
fn probe_dir_fd_case_sensitivity(dir_fd: std::os::fd::RawFd) -> Option<bool> {
    // Open an independent directory file description positioned at offset 0 so probing never
    // shares or disturbs the caller's `dir_fd` directory offset.
    let dup_fd = unsafe {
        libc::openat(
            dir_fd,
            c".".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if dup_fd < 0 {
        return None;
    }
    let dirp = unsafe { libc::fdopendir(dup_fd) };
    if dirp.is_null() {
        unsafe {
            libc::close(dup_fd);
        }
        return None;
    }

    struct DirGuard(*mut libc::DIR);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            unsafe {
                libc::closedir(self.0);
            }
        }
    }
    let _guard = DirGuard(dirp);

    let mut inspected: usize = 0;
    while inspected < 64 {
        let dent = unsafe { libc::readdir(dirp) };
        if dent.is_null() {
            break;
        }
        let name_bytes = unsafe { std::ffi::CStr::from_ptr((*dent).d_name.as_ptr()).to_bytes() };
        if name_bytes == b"." || name_bytes == b".." || name_bytes.is_empty() {
            continue;
        }
        inspected += 1;
        let Some(alpha_idx) = name_bytes.iter().position(|b| b.is_ascii_alphabetic()) else {
            continue;
        };
        let mut toggled = name_bytes.to_vec();
        toggled[alpha_idx] = if toggled[alpha_idx].is_ascii_lowercase() {
            toggled[alpha_idx].to_ascii_uppercase()
        } else {
            toggled[alpha_idx].to_ascii_lowercase()
        };
        let (Ok(c_orig), Ok(c_toggled)) = (CString::new(name_bytes), CString::new(toggled)) else {
            continue;
        };
        let mut st_orig: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::fstatat(
                dir_fd,
                c_orig.as_ptr(),
                &mut st_orig,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            continue;
        }
        let mut st_toggled: libc::stat = unsafe { std::mem::zeroed() };
        let toggled_rc = unsafe {
            libc::fstatat(
                dir_fd,
                c_toggled.as_ptr(),
                &mut st_toggled,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if toggled_rc != 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
                // Re-verify the original entry still exists so a concurrent unlink cannot spoof
                // case-sensitivity.
                let mut st_orig_again: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe {
                    libc::fstatat(
                        dir_fd,
                        c_orig.as_ptr(),
                        &mut st_orig_again,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                {
                    return Some(true);
                }
            }
            continue;
        }
        if st_toggled.st_dev != st_orig.st_dev || st_toggled.st_ino != st_orig.st_ino {
            return Some(true);
        }
        return Some(false);
    }
    None
}

#[cfg(target_os = "linux")]
fn verify_linux_mount_enforces_posix_permissions_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
) -> Result<()> {
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open fd and `sfs` is writable memory.
    if unsafe { libc::fstatfs(fd, &mut sfs) } != 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to fstatfs {label} at {}",
                display_path.display()
            )
        });
    }
    if !linux_fs_type_is_trusted_local_posix(sfs.f_type as i64) {
        bail!(
            "refusing {label} at {} on non-local or non-POSIX-allowlisted Linux filesystem (f_type=0x{:x})",
            display_path.display(),
            sfs.f_type as u64
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn linux_read_xattr_bytes(
    fd: std::os::fd::RawFd,
    xattr: &std::ffi::CStr,
    display_path: &Path,
    label: &str,
    kind: &str,
) -> Result<Option<Vec<u8>>> {
    // SAFETY: `fd` is a valid open fd, `xattr` is NUL-terminated, NULL/0 queries size.
    let size = unsafe { libc::fgetxattr(fd, xattr.as_ptr(), std::ptr::null_mut(), 0) };
    if size < 0 {
        let err = io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(None);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to inspect {kind} ACL on {label} at {}",
                display_path.display()
            )
        });
    }
    let size = size as usize;
    if size == 0 {
        return Ok(Some(Vec::new()));
    }
    if size > 65_536 {
        bail!(
            "{kind} ACL xattr on {label} at {} exceeds 64 KiB",
            display_path.display()
        );
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` has `size` writable bytes and `fd`/`xattr` are valid.
    let n = unsafe {
        libc::fgetxattr(
            fd,
            xattr.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            buf.len(),
        )
    };
    if n < 0 {
        let err = io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(None);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to read {kind} ACL on {label} at {}",
                display_path.display()
            )
        });
    }
    buf.truncate(n as usize);
    Ok(Some(buf))
}

/// [R12-NS-H2 + R12-NS-M8 + R13-M3 + R14] On Linux, enforces the strict local POSIX filesystem
/// allowlist and rejects any POSIX/NFSv4 ACL extended attribute (`system.posix_acl_access`,
/// `system.posix_acl_default`, `system.nfs4_acl`).
#[cfg(target_os = "linux")]
fn verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> Result<()> {
    verify_linux_mount_enforces_posix_permissions_on_fd(fd, display_path, label)?;
    if linux_read_xattr_bytes(fd, c"system.nfs4_acl", display_path, label, "NFSv4")?.is_some() {
        bail!(
            "refusing unsafe NFSv4 ACL on {label} at {}",
            display_path.display()
        );
    }
    if linux_read_xattr_bytes(
        fd,
        c"system.posix_acl_access",
        display_path,
        label,
        "POSIX access",
    )?
    .is_some()
    {
        bail!(
            "refusing unsafe POSIX access ACL on {label} at {}",
            display_path.display()
        );
    }
    if is_dir
        && linux_read_xattr_bytes(
            fd,
            c"system.posix_acl_default",
            display_path,
            label,
            "POSIX default",
        )?
        .is_some()
    {
        bail!(
            "refusing unsafe POSIX default ACL on {label} at {}",
            display_path.display()
        );
    }
    Ok(())
}

/// [R14-H3] On Linux, enforces the local POSIX filesystem allowlist and rejects NFSv4 ACLs or
/// non-owner write-granting POSIX access ACLs on strict ancestor directories.
#[cfg(target_os = "linux")]
fn verify_no_unsafe_ancestor_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
) -> Result<()> {
    verify_linux_mount_enforces_posix_permissions_on_fd(fd, display_path, label)?;
    if linux_read_xattr_bytes(fd, c"system.nfs4_acl", display_path, label, "NFSv4")?.is_some() {
        bail!(
            "refusing unsafe NFSv4 ACL on {label} at {}",
            display_path.display()
        );
    }
    if let Some(raw) = linux_read_xattr_bytes(
        fd,
        c"system.posix_acl_access",
        display_path,
        label,
        "POSIX access",
    )? && linux_posix_acl_grants_non_owner_write(&raw)
    {
        bail!(
            "refusing unsafe write-granting POSIX access ACL on {label} at {}",
            display_path.display()
        );
    }
    Ok(())
}

/// [R12-NS-H2] On Linux, removes any inherited POSIX ACL xattrs on a newly created descriptor and
/// re-verifies none remain.
#[cfg(target_os = "linux")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> Result<()> {
    let mut xattrs: Vec<&std::ffi::CStr> = vec![c"system.posix_acl_access"];
    if is_dir {
        xattrs.push(c"system.posix_acl_default");
    }
    for xattr in xattrs {
        // SAFETY: `fd` is a valid open fd and `xattr` is NUL-terminated.
        let rc = unsafe { libc::fremovexattr(fd, xattr.as_ptr()) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if !matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Err(err).with_context(|| {
                    format!(
                        "failed to clear POSIX ACL xattr {:?} on {label} at {}",
                        xattr,
                        display_path.display()
                    )
                });
            }
        }
    }
    verify_no_unsafe_acl_on_fd(fd, display_path, label, is_dir)
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_no_unsafe_acl_on_fd(
    _fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "descriptor ACL inspection is not implemented on this Unix platform for {label} at {}",
            display_path.display()
        ),
    )
    .into())
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_no_unsafe_ancestor_acl_on_fd(
    _fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
) -> Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "ancestor ACL inspection is not implemented on this Unix platform for {label} at {}",
            display_path.display()
        ),
    )
    .into())
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn clear_and_verify_no_unsafe_acl_on_fd(
    _fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "descriptor ACL clearing and inspection is not implemented on this Unix platform for {label} at {}",
            display_path.display()
        ),
    )
    .into())
}

/// [R13-H3 + R13-M3] Verifies an already-opened private secret file descriptor is a single-link
/// regular file (`nlink == 1`) owned by the current effective UID (`uid == geteuid()`), has exact
/// mode `0600` (no group/world/exec/special bits), and carries NO unsafe extended/POSIX/NFSv4 ACL.
pub fn verify_private_file_fd_owner_mode_and_acl(
    file: &std::fs::File,
    path: &Path,
    label: &str,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (file, label);
        Err(unsupported_non_unix_private_write_err(
            path,
            "verify private file ownership, mode, and ACL",
        ))
    }

    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::MetadataExt as _;

        let meta = file
            .metadata()
            .with_context(|| format!("failed to fstat {label} at {}", path.display()))?;
        if !meta.file_type().is_file() {
            bail!("{label} at {} is not a regular file", path.display());
        }
        if meta.nlink() != 1 {
            bail!(
                "{label} at {} has hard-link count {} (expected 1)",
                path.display(),
                meta.nlink()
            );
        }
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            bail!(
                "{label} at {} is owned by uid {} (expected euid {euid})",
                path.display(),
                meta.uid()
            );
        }
        let mode = meta.mode() & 0o7777;
        if mode != 0o600 {
            bail!(
                "{label} at {} has mode {:04o} (expected 0600)",
                path.display(),
                mode
            );
        }
        verify_no_unsafe_acl_on_fd(file.as_raw_fd(), path, label, false)?;
        Ok(())
    }
}

#[cfg(unix)]
const MAX_SUMMARY_PARENT_WALK_SYMLINKS: usize = 16;

#[cfg(unix)]
enum SummaryParentWalkComp {
    Parent,
    Normal(std::ffi::OsString),
}

#[cfg(unix)]
fn push_summary_walk_comps_back(path: &Path, queue: &mut VecDeque<SummaryParentWalkComp>) {
    for comp in path.components() {
        match comp {
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => queue.push_back(SummaryParentWalkComp::Parent),
            Component::Normal(seg) => {
                queue.push_back(SummaryParentWalkComp::Normal(seg.to_os_string()));
            }
        }
    }
}

#[cfg(unix)]
fn push_summary_walk_comps_front(path: &Path, queue: &mut VecDeque<SummaryParentWalkComp>) {
    let mut comps = Vec::new();
    for comp in path.components() {
        match comp {
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => comps.push(SummaryParentWalkComp::Parent),
            Component::Normal(seg) => {
                comps.push(SummaryParentWalkComp::Normal(seg.to_os_string()));
            }
        }
    }
    for comp in comps.into_iter().rev() {
        queue.push_front(comp);
    }
}

#[cfg(unix)]
fn verify_ancestor_dir_fd_safe_no_acl(
    dir_file: &fs::File,
    ancestor: &Path,
    euid: libc::uid_t,
    label: &str,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::MetadataExt as _;

    let meta = dir_file.metadata().with_context(|| {
        format!(
            "failed to fstat ancestor directory {} for {label}",
            ancestor.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "ancestor path {} for {label} is not a directory",
            ancestor.display()
        );
    }
    let uid = meta.uid();
    let mode = meta.mode() & 0o7777;
    let trusted_owner = uid == euid || uid == 0;
    let protected_write = (mode & 0o022) == 0 || (mode & 0o1000) != 0;
    if !trusted_owner || !protected_write {
        bail!(
            "refusing untrusted/replaceable ancestor directory {} for {label} \
             (uid={uid}, euid={euid}, mode={mode:04o}; requires owner/root and non-group/world-writable or sticky)",
            ancestor.display()
        );
    }
    verify_no_unsafe_ancestor_acl_on_fd(
        dir_file.as_raw_fd(),
        ancestor,
        &format!("ancestor directory of {label}"),
    )?;
    Ok(())
}

#[cfg(unix)]
fn verify_final_parent_dir_fd_safe_no_acl(
    dir_file: &fs::File,
    parent: &Path,
    euid: libc::uid_t,
    label: &str,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::MetadataExt as _;

    let meta = dir_file.metadata().with_context(|| {
        format!(
            "failed to fstat parent directory {} for {label}",
            parent.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "parent path {} for {label} is not a directory",
            parent.display()
        );
    }
    let uid = meta.uid();
    let mode = meta.mode() & 0o7777;
    let owner_private_write = uid == euid && (mode & 0o022) == 0;
    let sticky_trusted_owner = (mode & 0o1000) != 0 && (uid == euid || uid == 0);
    if !owner_private_write && !sticky_trusted_owner {
        bail!(
            "refusing untrusted/replaceable parent directory {} for {label} \
             (uid={uid}, euid={euid}, mode={mode:04o}; requires owner-only write or sticky owner/root directory)",
            parent.display()
        );
    }
    verify_no_unsafe_acl_on_fd(
        dir_file.as_raw_fd(),
        parent,
        &format!("parent directory of {label}"),
        true,
    )?;
    Ok(())
}

#[cfg(unix)]
fn open_root_verified_summary_dir_fd(
    euid: libc::uid_t,
    is_final: bool,
    label: &str,
) -> Result<fs::File> {
    use std::os::fd::FromRawFd as _;

    // SAFETY: static NUL-terminated path `"/"`.
    let fd = unsafe {
        libc::open(
            c"/".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("failed to open root directory '/' for {label}"));
    }
    // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
    let root_file = unsafe { fs::File::from_raw_fd(fd) };
    if is_final {
        verify_final_parent_dir_fd_safe_no_acl(&root_file, Path::new("/"), euid, label)?;
    } else {
        verify_ancestor_dir_fd_safe_no_acl(&root_file, Path::new("/"), euid, label)?;
    }
    Ok(root_file)
}

#[cfg(unix)]
fn readlinkat_summary_os_string(
    dirfd: std::os::fd::RawFd,
    name: &std::ffi::CStr,
    display_path: &Path,
    label: &str,
) -> Result<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt as _;

    let mut cap: usize = 256;
    loop {
        let mut buf = vec![0u8; cap];
        // SAFETY: `dirfd` is an open directory fd, `name` is NUL-terminated, and `buf` is writable.
        let n = unsafe {
            libc::readlinkat(
                dirfd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to readlinkat ancestor symlink {} for {label}",
                    display_path.display()
                )
            });
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return Ok(std::ffi::OsString::from_vec(buf));
        }
        if cap >= 65_536 {
            bail!(
                "ancestor symlink target at {} for {label} exceeds 64 KiB",
                display_path.display()
            );
        }
        cap *= 2;
    }
}

/// [R12-NS-H2 + R12-NS-H3 + R13-H5 + R14-H3 + R15-M8 + R15-M9] Unified root-anchored trusted
/// directory walk from `/` down to `parent` component-by-component via
/// `openat(cur_fd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`:
/// 1. Verifies EVERY traversed strict ancestor directory for ownership (`euid` or `root`),
///    non-untrusted-writability (`mode & 0o022 == 0 || sticky`), trusted local POSIX mount, and
///    absence of write-granting extended/POSIX/NFSv4 ACLs BEFORE descending or creating children.
/// 2. Follows symlinks (such as macOS `/var -> private/var`, `/tmp -> private/tmp`, or trusted
///    owner-controlled directory aliases) ONLY up to bounded depth when BOTH the enclosing
///    directory and the symlink itself are owned by `euid` or `root` and the enclosing directory
///    is non-untrusted-writable/sticky (and refuses final symlinks when `refuse_final_symlink` is
///    set), walking every resolved target component through the exact same trust checks BEFORE
///    creating any missing descendant!
/// 3. When `create_missing` is true, creates missing directory components step-by-step via
///    `mkdirat(cur_fd, name, 0o700)` ONLY inside an ALREADY-VERIFIED containing directory,
///    enforces `fchmod(0o700)` and strips/verifies zero unsafe ACLs on newly created directories,
///    and when `fsync_created_and_parents` is true establishes containing-parent `fsync` barriers
///    on every created AND existing component (plus newly created and final directories) so newly
///    created ancestors survive power loss and retries never skip a failed barrier.
/// 4. Strictly verifies the final parent directory for trusted non-replaceable ownership/mode,
///    trusted local POSIX mount, and ZERO extended/POSIX/NFSv4 ACLs before returning its pinned
///    `fs::File` descriptor.
#[cfg(unix)]
fn open_or_create_verified_parent_dir_no_acl(
    parent: &Path,
    label: &str,
    create_missing: bool,
    refuse_final_symlink: bool,
    fsync_created_and_parents: bool,
) -> Result<fs::File> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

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
        std::env::current_dir()
            .with_context(|| {
                format!(
                    "failed to determine current working directory for {label} parent {}",
                    effective.display()
                )
            })?
            .join(effective)
    };

    let mut queue = VecDeque::new();
    push_summary_walk_comps_back(&abs_parent, &mut queue);

    let mut cur_file = open_root_verified_summary_dir_fd(euid, queue.is_empty(), label)?;
    let mut cur_path = PathBuf::from("/");
    let mut symlinks_followed: usize = 0;

    while let Some(comp) = queue.pop_front() {
        let is_final = queue.is_empty();
        match comp {
            SummaryParentWalkComp::Parent => {
                let next_path = cur_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("/"));
                // SAFETY: `cur_file` is an open verified directory fd and `".."` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c"..".as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error()).with_context(|| {
                        format!(
                            "failed to open '..' from {} for {label}",
                            cur_path.display()
                        )
                    });
                }
                // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                let next_file = unsafe { fs::File::from_raw_fd(fd) };
                if is_final {
                    verify_final_parent_dir_fd_safe_no_acl(&next_file, &next_path, euid, label)?;
                } else {
                    verify_ancestor_dir_fd_safe_no_acl(&next_file, &next_path, euid, label)?;
                }
                cur_file = next_file;
                cur_path = next_path;
            }
            SummaryParentWalkComp::Normal(seg) => {
                let c_name = CString::new(seg.as_bytes()).map_err(|_| {
                    anyhow!(
                        "parent directory path component for {label} contains NUL byte: {}",
                        effective.display()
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
                        verify_final_parent_dir_fd_safe_no_acl(
                            &next_file, &next_path, euid, label,
                        )?;
                    } else {
                        verify_ancestor_dir_fd_safe_no_acl(&next_file, &next_path, euid, label)?;
                    }
                    if fsync_created_and_parents {
                        // [R9-NS-M5 + R15-M9] Sync the containing parent directory EVEN on the
                        // existing-directory branch so retries after a failed parent `fsync`
                        // cannot skip the durability barrier for directories already on disk.
                        fsync_durable_dir_fd(
                            cur_file.as_raw_fd(),
                            &cur_path,
                            "containing parent directory for existing component",
                        )?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                let open_err = io::Error::last_os_error();
                if create_missing && open_err.raw_os_error() == Some(libc::ENOENT) {
                    // [R15-M8] `cur_file` has ALREADY passed `verify_ancestor_dir_fd_safe_no_acl`
                    // (ownership, mode, mount, and ACL trust) before creating any child directory!
                    // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                    let mk_rc =
                        unsafe { libc::mkdirat(cur_file.as_raw_fd(), c_name.as_ptr(), 0o700) };
                    let created_by_us = if mk_rc == 0 {
                        true
                    } else {
                        let mk_err = io::Error::last_os_error();
                        if mk_err.raw_os_error() == Some(libc::EEXIST) {
                            false
                        } else {
                            return Err(mk_err).with_context(|| {
                                format!(
                                    "failed to create private 0o700 directory {} for {label}",
                                    next_path.display()
                                )
                            });
                        }
                    };

                    if fsync_created_and_parents {
                        // [R9-NS-M5 + R15-M9] Containing-parent durability barrier immediately
                        // after `mkdirat` (and on `EEXIST` races where another attempt left the
                        // entry visible before syncing its parent).
                        fsync_durable_dir_fd(
                            cur_file.as_raw_fd(),
                            &cur_path,
                            "containing parent directory after mkdirat",
                        )?;
                        #[cfg(test)]
                        if created_by_us {
                            SUMMARY_DIR_CREATE_PARENT_FSYNCS
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }

                    // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                    let new_fd = unsafe {
                        libc::openat(
                            cur_file.as_raw_fd(),
                            c_name.as_ptr(),
                            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        )
                    };
                    if new_fd < 0 {
                        let err = io::Error::last_os_error();
                        return Err(err).with_context(|| {
                            format!(
                                "failed to open newly created directory {} with O_DIRECTORY|O_NOFOLLOW for {label}",
                                next_path.display()
                            )
                        });
                    }
                    // SAFETY: `new_fd` was just returned by `openat` and is exclusively owned here.
                    let next_file = unsafe { fs::File::from_raw_fd(new_fd) };
                    let meta = next_file.metadata().with_context(|| {
                        format!(
                            "failed to fstat newly created directory {} for {label}",
                            next_path.display()
                        )
                    })?;
                    if !meta.file_type().is_dir() {
                        bail!(
                            "newly created path for {label} is not a directory: {}",
                            next_path.display()
                        );
                    }
                    if created_by_us {
                        if meta.uid() != euid {
                            bail!(
                                "newly created directory {} for {label} is owned by uid {} (expected euid {euid})",
                                next_path.display(),
                                meta.uid()
                            );
                        }
                        next_file
                            .set_permissions(fs::Permissions::from_mode(0o700))
                            .with_context(|| {
                                format!(
                                    "failed to fchmod 0700 newly created directory {} for {label}",
                                    next_path.display()
                                )
                            })?;
                        clear_and_verify_no_unsafe_acl_on_fd(
                            next_file.as_raw_fd(),
                            &next_path,
                            "newly created private directory",
                            true,
                        )?;
                        if fsync_created_and_parents {
                            fsync_durable_dir_fd(
                                next_file.as_raw_fd(),
                                &next_path,
                                "newly created directory",
                            )?;
                        }
                    }
                    if is_final {
                        verify_final_parent_dir_fd_safe_no_acl(
                            &next_file, &next_path, euid, label,
                        )?;
                    } else {
                        verify_ancestor_dir_fd_safe_no_acl(&next_file, &next_path, euid, label)?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                // SAFETY: `cur_file` is an open directory fd, `c_name` is NUL-terminated, `st` writable.
                let lstat_ok = matches!(
                    open_err.raw_os_error(),
                    Some(libc::ELOOP | libc::ENOTDIR)
                ) && unsafe {
                    libc::fstatat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK;

                if lstat_ok {
                    if is_final && refuse_final_symlink {
                        bail!(
                            "refusing to use symlink as private output directory {}",
                            next_path.display()
                        );
                    }
                    let cur_meta = cur_file.metadata().with_context(|| {
                        format!(
                            "failed to fstat enclosing directory {} of symlink {} for {label}",
                            cur_path.display(),
                            next_path.display()
                        )
                    })?;
                    let cur_mode = cur_meta.mode() & 0o7777;
                    let cur_trusted = (cur_meta.uid() == 0 || cur_meta.uid() == euid)
                        && ((cur_mode & 0o022) == 0 || (cur_mode & 0o1000) != 0);
                    if !cur_trusted {
                        bail!(
                            "refusing symlink {} inside unprotected directory {} for {label} (uid={}, euid={euid}, mode={cur_mode:04o})",
                            next_path.display(),
                            cur_path.display(),
                            cur_meta.uid()
                        );
                    }
                    if st.st_uid != 0 && st.st_uid != euid {
                        bail!(
                            "refusing untrusted symlink {} for {label} owned by uid {} (expected euid {euid} or root)",
                            next_path.display(),
                            st.st_uid
                        );
                    }
                    symlinks_followed += 1;
                    if symlinks_followed > MAX_SUMMARY_PARENT_WALK_SYMLINKS {
                        bail!(
                            "too many symlinks (> {MAX_SUMMARY_PARENT_WALK_SYMLINKS}) while resolving parent directory {} for {label}",
                            effective.display()
                        );
                    }
                    let link_target = readlinkat_summary_os_string(
                        cur_file.as_raw_fd(),
                        &c_name,
                        &next_path,
                        label,
                    )?;
                    let target_bytes = link_target.as_bytes();
                    if target_bytes.is_empty() {
                        bail!(
                            "symlink {} for {label} has an empty target",
                            next_path.display()
                        );
                    }
                    push_summary_walk_comps_front(Path::new(&link_target), &mut queue);
                    if target_bytes[0] == b'/' {
                        cur_file = open_root_verified_summary_dir_fd(euid, queue.is_empty(), label)?;
                        cur_path = PathBuf::from("/");
                    } else if queue.is_empty() {
                        // Relative symlink resolving directly to `cur_file` (e.g., `alias -> .`).
                        verify_final_parent_dir_fd_safe_no_acl(&cur_file, &cur_path, euid, label)?;
                    }
                    continue;
                }

                return Err(open_err).with_context(|| {
                    format!(
                        "failed to open {} directory {} for {label}",
                        if is_final { "parent" } else { "ancestor" },
                        next_path.display()
                    )
                });
            }
        }
    }

    if fsync_created_and_parents {
        fsync_durable_dir_fd(
            cur_file.as_raw_fd(),
            &cur_path,
            "final output directory",
        )?;
    }

    Ok(cur_file)
}

#[cfg(unix)]
fn open_verified_parent_dir_no_acl(parent: &Path, label: &str) -> Result<fs::File> {
    open_or_create_verified_parent_dir_no_acl(parent, label, false, false, false)
}

#[cfg(test)]
thread_local! {
    static TEST_CASE_SENSITIVE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// [R11-NS-M5 + R13-M4] Detects whether the volume/directory containing `dir` (or its nearest
/// existing ancestor) is case-sensitive:
/// - On macOS, queries `fpathconf(dirfd, _PC_CASE_SENSITIVE)` (`0` = confirmed case-insensitive
///   APFS/HFS+; `1` = case-sensitive APFS/HFS+; `-1`/error defaults to case-sensitive).
/// - On Linux, queries `ioctl(dirfd, FS_IOC_GETFLAGS, &flags)` and checks `FS_CASEFOLD_FL`
///   (`0x4000_0000`, e.g. ext4/f2fs per-directory case folding); returns `false` when set and
///   defaults to `true` on `ENOTTY`/`EOPNOTSUPP` or unsupported filesystems.
/// - On other Unix platforms, treats filesystems as case-sensitive.
/// - On Windows, treats paths as case-insensitive.
fn dir_is_case_sensitive(dir: &Path) -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_CASE_SENSITIVE_OVERRIDE.get() {
        return forced;
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;

        let mut cur = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let existing: &Path = loop {
            match fs::metadata(cur) {
                Ok(meta) if meta.is_dir() => break cur,
                Ok(_) => match cur.parent() {
                    Some(p) if !p.as_os_str().is_empty() => cur = p,
                    _ => break Path::new("."),
                },
                Err(_) => match cur.parent() {
                    Some(p) if !p.as_os_str().is_empty() => cur = p,
                    _ => break Path::new("."),
                },
            }
        };
        let Ok(c_dir) = CString::new(existing.as_os_str().as_bytes()) else {
            return true;
        };
        // SAFETY: `c_dir` is a valid NUL-terminated path.
        let fd = unsafe {
            libc::open(
                c_dir.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return true;
        }
        // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
        let dir_file = unsafe { fs::File::from_raw_fd(fd) };

        #[cfg(target_os = "macos")]
        {
            // SAFETY: `dir_file.as_raw_fd()` is a valid open directory fd.
            let res = unsafe { libc::fpathconf(dir_file.as_raw_fd(), libc::_PC_CASE_SENSITIVE) };
            res != 0
        }

        #[cfg(target_os = "linux")]
        {
            let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
            // SAFETY: `dir_file.as_raw_fd()` is a valid open directory fd and `sfs` is writable.
            let sfs_rc = unsafe { libc::fstatfs(dir_file.as_raw_fd(), &mut sfs) };
            let f_type = if sfs_rc == 0 {
                Some(sfs.f_type as i64)
            } else {
                None
            };
            let mut flags: libc::c_int = 0;
            // SAFETY: `dir_file.as_raw_fd()` is a valid open directory fd and Linux `FS_IOC_GETFLAGS`
            // writes an `int` bitmask into `flags`.
            let ioctl_rc =
                unsafe { libc::ioctl(dir_file.as_raw_fd(), libc::FS_IOC_GETFLAGS, &mut flags) };
            let fs_ioc_flags = if ioctl_rc == 0 {
                Some(flags as u32)
            } else {
                None
            };
            let live_probe = if f_type
                .is_some_and(linux_fs_type_may_be_case_insensitive_without_casefold_flag)
            {
                probe_dir_fd_case_sensitivity(dir_file.as_raw_fd())
            } else {
                None
            };
            linux_dir_is_case_sensitive_from_metadata(f_type, fs_ioc_flags, live_probe)
        }
    }

    #[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
    {
        let _ = dir;
        true
    }

    #[cfg(not(unix))]
    {
        let _ = dir;
        !cfg!(target_os = "windows")
    }
}

/// [R12-NS-M10/L3] Public wrapper querying the actual volume case-sensitivity of `dir` (or its
/// nearest existing ancestor directory), e.g. `fpathconf(_PC_CASE_SENSITIVE)` on macOS.
pub fn dir_is_case_sensitive_for_path(dir: &Path) -> bool {
    dir_is_case_sensitive(dir)
}

/// [R6-N-H1] Computes the domain-separated SHA-384 close-time audit acknowledgment MAC binding
/// the Relay's verified close-time fast-body audit `(conn_id, turns_audited, records_audited)` to
/// the session's disclosed TLS secret `z` before the Verifier signs `anti_body_tamper_ok = true`.
///
/// Exact preimage:
/// `b"noldor-v1-close-audit-ack\0" || z || conn_id.to_be_bytes() || turns_audited.to_be_bytes() || records_audited.to_be_bytes()`.
pub fn compute_close_audit_ack_mac(
    z: &[u8; 32],
    conn_id: u64,
    turns_audited: u32,
    records_audited: u32,
) -> [u8; 48] {
    let mut hasher = Sha384::new();
    hasher.update(CLOSE_AUDIT_ACK_DOMAIN);
    hasher.update(z);
    hasher.update(conn_id.to_be_bytes());
    hasher.update(turns_audited.to_be_bytes());
    hasher.update(records_audited.to_be_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

/// Constant-time verification helper matching [`compute_close_audit_ack_mac`].
pub fn verify_close_audit_ack_mac(
    z: &[u8; 32],
    conn_id: u64,
    turns_audited: u32,
    records_audited: u32,
    mac: &[u8; 48],
) -> bool {
    let expected = compute_close_audit_ack_mac(z, conn_id, turns_audited, records_audited);
    bool::from(expected.ct_eq(mac))
}

/// Canonical 96-char lowercase hex SHA-384 digest committed in [`TurnLeafRecord::tool_calls_digest_sha384`]
/// when a turn has zero attested tool calls (`SHA-384("")`).
pub fn empty_tool_calls_digest_sha384_hex() -> String {
    hex::encode(sha384_bytes(b""))
}

// ============================================================================
// 2. Honest 3-Tier Assurance Classification
// ============================================================================

/// Honest 3-tier classification of what a [`NoldorSummaryReceipt`] cryptographically guarantees.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum AssuranceTier {
    /// Private local repo / multi-turn tool use (proves API/model/effort/nullifier/continuity; local tools Prover-controlled).
    ApiProvenance,
    /// Pinned public repo commit / OCI digest with verifiable replay against encrypted audit archive.
    PinnedSandbox,
    /// 1 turn, zero tools, Turn-1 single user prompt, strict anti-forcing (genuinely end-to-end uncheatable XYZ -> ABC).
    PureInference,
}

impl AssuranceTier {
    /// Returns the canonical kebab-case identifier for this assurance tier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ApiProvenance => "api-provenance",
            Self::PinnedSandbox => "pinned-sandbox",
            Self::PureInference => "pure-inference",
        }
    }
}

impl fmt::Display for AssuranceTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validates that `s` is a well-formed pinned repository commit hash or OCI image digest:
/// - 40 ASCII hex characters (Git SHA-1), OR
/// - 64 ASCII hex characters (Git SHA-256), OR
/// - `"sha256:"` followed by exactly 64 ASCII hex characters (OCI SHA-256 image digest), OR
/// - `"sha384:"` followed by exactly 96 ASCII hex characters (OCI SHA-384 image digest).
///
/// Leading or trailing whitespace is strictly rejected.
pub fn is_valid_repo_commit_or_digest(s: &str) -> bool {
    let t = s.trim();
    if t != s {
        return false;
    }
    let is_ascii_hex = |h: &str, expected_len: usize| -> bool {
        h.len() == expected_len && h.bytes().all(|b| b.is_ascii_hexdigit())
    };
    if let Some(rest) = t.strip_prefix("sha256:") {
        is_ascii_hex(rest, 64)
    } else if let Some(rest) = t.strip_prefix("sha384:") {
        is_ascii_hex(rest, 96)
    } else {
        is_ascii_hex(t, 40) || is_ascii_hex(t, 64)
    }
}

/// Classifies an attested session into its honest [`AssuranceTier`]:
/// - `PureInference` iff `turns_count == 1 && !any_tools_seen && strict_anti_forcing_ok &&
///   pure_single_user_turn && all_turns_completed_2xx && chain_verified && anti_body_tamper_ok &&
///   !had_session_abort_or_error && crate::policy::is_known_llm_host(host)`
/// - Else `PinnedSandbox` iff `turns_count > 0 && strict_anti_forcing_ok &&
///   all_turns_completed_2xx && !had_session_abort_or_error && chain_verified &&
///   anti_body_tamper_ok && crate::policy::is_known_llm_host(host) &&
///   repo_commit_sha.is_some_and(is_valid_repo_commit_or_digest)`
/// - Else `ApiProvenance`.
#[allow(clippy::too_many_arguments)]
pub fn classify_assurance_tier(
    turns_count: usize,
    any_tools_seen: bool,
    strict_anti_forcing_ok: bool,
    pure_single_user_turn: bool,
    all_turns_completed_2xx: bool,
    chain_verified: bool,
    anti_body_tamper_ok: bool,
    had_session_abort_or_error: bool,
    host: &str,
    repo_commit_sha: Option<&str>,
) -> AssuranceTier {
    if turns_count == 1
        && !any_tools_seen
        && strict_anti_forcing_ok
        && pure_single_user_turn
        && all_turns_completed_2xx
        && chain_verified
        && anti_body_tamper_ok
        && !had_session_abort_or_error
        && crate::policy::is_known_llm_host(host)
    {
        AssuranceTier::PureInference
    } else if turns_count > 0
        && strict_anti_forcing_ok
        && all_turns_completed_2xx
        && !had_session_abort_or_error
        && chain_verified
        && anti_body_tamper_ok
        && crate::policy::is_known_llm_host(host)
        && repo_commit_sha.is_some_and(is_valid_repo_commit_or_digest)
    {
        AssuranceTier::PinnedSandbox
    } else {
        AssuranceTier::ApiProvenance
    }
}

// ============================================================================
// 3. SHA-384 Merkle Tree & Inclusion Proofs (RFC 6962-Style Domain Separation)
// ============================================================================

/// Canonical per-turn metadata committed into each leaf of a session's SHA-384 Merkle tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnLeafRecord {
    pub turn_index: u64,
    #[serde(deserialize_with = "deserialize_bounded_request_line")]
    pub request_line: String,
    /// 96-char lowercase hex SHA-384 digest of the raw attested request body bytes.
    #[serde(deserialize_with = "deserialize_bounded_hex_digest")]
    pub request_body_sha384: String,
    /// 96-char lowercase hex SHA-384 digest of the raw attested response body bytes.
    #[serde(deserialize_with = "deserialize_bounded_hex_digest")]
    pub response_body_sha384: String,
    #[serde(deserialize_with = "deserialize_bounded_canonical_model")]
    pub canonical_model: String,
    #[serde(deserialize_with = "deserialize_bounded_reasoning_effort")]
    pub reasoning_effort: String,
    /// 96-char lowercase hex SHA-384 digest of attested tool calls (`SHA-384("")` when none).
    #[serde(deserialize_with = "deserialize_bounded_hex_digest")]
    pub tool_calls_digest_sha384: String,
}

/// A single sibling step along a SHA-384 Merkle inclusion proof path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    #[serde(deserialize_with = "deserialize_bounded_hex_digest")]
    pub sibling_sha384_hex: String,
    pub sibling_is_left: bool,
}

/// Self-describing SHA-384 Merkle inclusion proof for leaf `leaf_index` out of `total_leaves`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub total_leaves: usize,
    #[serde(deserialize_with = "deserialize_bounded_merkle_steps")]
    pub steps: Vec<MerkleProofStep>,
}

#[inline]
fn update_len_prefixed(hasher: &mut Sha384, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

/// Computes the domain-separated, length-prefixed SHA-384 leaf digest for a [`TurnLeafRecord`].
///
/// Prefixing with `MERKLE_LEAF_DOMAIN` (`\x00noldor/turn-leaf/v1\0`) and length-framing every
/// variable-length field eliminates both field-boundary ambiguity and leaf/internal-node
/// second-preimage collisions.
pub fn compute_turn_leaf_sha384(rec: &TurnLeafRecord) -> [u8; 48] {
    let mut hasher = Sha384::new();
    hasher.update(MERKLE_LEAF_DOMAIN);
    hasher.update(rec.turn_index.to_be_bytes());
    update_len_prefixed(&mut hasher, rec.request_line.as_bytes());
    update_len_prefixed(&mut hasher, rec.request_body_sha384.as_bytes());
    update_len_prefixed(&mut hasher, rec.response_body_sha384.as_bytes());
    update_len_prefixed(&mut hasher, rec.canonical_model.as_bytes());
    update_len_prefixed(&mut hasher, rec.reasoning_effort.as_bytes());
    update_len_prefixed(&mut hasher, rec.tool_calls_digest_sha384.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

#[inline]
fn hash_merkle_node(left: &[u8; 48], right: &[u8; 48]) -> [u8; 48] {
    let mut hasher = Sha384::new();
    hasher.update(MERKLE_NODE_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

/// Computes the domain-separated SHA-384 Merkle root over `leaves`.
///
/// - Empty slice: returns `SHA-384(b"noldor/empty-merkle/v1")`.
/// - Single leaf: returns `leaves[0]`.
/// - Odd layer counts: promotes the lone rightmost node directly to the parent layer without
///   self-duplication (avoiding CVE-2012-2459 trailing-leaf duplication collisions).
pub fn compute_merkle_root_sha384(leaves: &[[u8; 48]]) -> [u8; 48] {
    if leaves.is_empty() {
        return sha384_bytes(EMPTY_MERKLE_DOMAIN);
    }
    if leaves.len() == 1 {
        return leaves[0];
    }

    let mut layer = leaves.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                next.push(hash_merkle_node(&layer[i], &layer[i + 1]));
            } else {
                // Promote lone rightmost node cleanly to the next level.
                next.push(layer[i]);
            }
            i += 2;
        }
        layer = next;
    }
    layer[0]
}

/// Fixed-size streaming SHA-384 Merkle frontier (`O(log n)` space, zero heap allocations per turn)
/// that computes the exact same root as [`compute_merkle_root_sha384`] (RFC 6962 domain-separated
/// SHA-384 with odd-node promotion, dedicated empty root, and unchanged single-leaf root).
///
/// Holds at most [`Self::MAX_LEVELS`] (`16`) binary subtree peaks, supporting up to `65,535`
/// leaves (`>= MAX_SUMMARY_TURNS = 16,384`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingMerkleFrontier {
    count: usize,
    peaks: [Option<[u8; 48]>; Self::MAX_LEVELS],
    last_leaf: Option<[u8; 48]>,
}

const _: () = assert!(MAX_SUMMARY_TURNS <= StreamingMerkleFrontier::MAX_LEAVES);

impl Default for StreamingMerkleFrontier {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingMerkleFrontier {
    /// Number of binary peak slots (`0..16`), supporting up to `2^16 - 1 = 65,535` leaves.
    pub const MAX_LEVELS: usize = 16;

    /// Maximum number of leaves accepted by a single frontier (`65,535`).
    pub const MAX_LEAVES: usize = (1usize << Self::MAX_LEVELS) - 1;

    /// Creates an empty Merkle frontier.
    pub const fn new() -> Self {
        Self {
            count: 0,
            peaks: [None; Self::MAX_LEVELS],
            last_leaf: None,
        }
    }

    /// Returns the number of leaves pushed into this frontier.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no leaves have been pushed yet.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns the most recently pushed leaf digest, if any.
    #[inline]
    pub const fn last_leaf(&self) -> Option<[u8; 48]> {
        self.last_leaf
    }

    /// Appends one leaf digest, merging equal-height subtrees with the older subtree on the left.
    pub fn push(&mut self, leaf: [u8; 48]) -> Result<()> {
        if self.count >= Self::MAX_LEAVES {
            bail!(
                "StreamingMerkleFrontier capacity exceeded (max {} leaves)",
                Self::MAX_LEAVES
            );
        }
        let mut cur = leaf;
        let mut level = 0usize;
        while let Some(left) = self.peaks[level].take() {
            cur = hash_merkle_node(&left, &cur);
            level += 1;
        }
        self.peaks[level] = Some(cur);
        self.count += 1;
        self.last_leaf = Some(leaf);
        Ok(())
    }

    /// Computes the current Merkle root without mutating the frontier.
    ///
    /// Matches [`compute_merkle_root_sha384`] byte-for-byte for every leaf count:
    /// - `count == 0`: `SHA-384(b"noldor/empty-merkle/v1")`.
    /// - `count == 1`: the single pushed leaf unchanged.
    /// - `count >= 2`: folds occupied peaks from lowest height to highest height with each older,
    ///   larger peak on the left (`hash_merkle_node(&older_left, &acc_right)`), reproducing
    ///   bottom-up odd-node promotion identically.
    pub fn root(&self) -> [u8; 48] {
        let mut acc: Option<[u8; 48]> = None;
        for peak in self.peaks.into_iter().flatten() {
            acc = Some(match acc {
                None => peak,
                Some(right) => hash_merkle_node(&peak, &right),
            });
        }
        acc.unwrap_or_else(|| sha384_bytes(EMPTY_MERKLE_DOMAIN))
    }

    /// Returns [`Self::root`] encoded as lowercase hexadecimal (96 ASCII hex chars).
    pub fn root_hex(&self) -> String {
        hex::encode(self.root())
    }
}

/// Pre-builds all levels of the SHA-384 Merkle tree (`levels[0] = leaves`, `levels.last()[0] = root`)
/// in O(n) time so multiple inclusion proofs can be extracted in O(log n) each without O(n^2) rebuilds.
fn build_merkle_levels(leaves: Vec<[u8; 48]>) -> Vec<Vec<[u8; 48]>> {
    if leaves.is_empty() {
        return Vec::new();
    }
    let mut levels: Vec<Vec<[u8; 48]>> = Vec::new();
    levels.push(leaves);
    while levels.last().is_some_and(|l| l.len() > 1) {
        let layer = levels.last().expect("non-empty levels");
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                next.push(hash_merkle_node(&layer[i], &layer[i + 1]));
            } else {
                // Promote lone rightmost node cleanly to the next level.
                next.push(layer[i]);
            }
            i += 2;
        }
        levels.push(next);
    }
    levels
}

/// Extracts a [`MerkleProof`] for `index` from pre-built Merkle tree `levels` in O(log n) time.
fn merkle_proof_from_levels(levels: &[Vec<[u8; 48]>], index: usize) -> Result<MerkleProof> {
    let Some(base) = levels.first() else {
        bail!("cannot compute Merkle proof for empty leaf list");
    };
    if base.is_empty() {
        bail!("cannot compute Merkle proof for empty leaf list");
    }
    if index >= base.len() {
        bail!(
            "Merkle proof leaf index {} out of bounds for {} leaves",
            index,
            base.len()
        );
    }

    let mut cur_idx = index;
    let mut steps = Vec::with_capacity(levels.len().saturating_sub(1));
    for layer in levels.iter().take_while(|l| l.len() > 1) {
        if cur_idx % 2 == 1 {
            steps.push(MerkleProofStep {
                sibling_sha384_hex: hex::encode(layer[cur_idx - 1]),
                sibling_is_left: true,
            });
        } else if cur_idx + 1 < layer.len() {
            steps.push(MerkleProofStep {
                sibling_sha384_hex: hex::encode(layer[cur_idx + 1]),
                sibling_is_left: false,
            });
        }
        // Else: lone odd rightmost node promoted; no sibling step emitted at this level.
        cur_idx /= 2;
    }

    Ok(MerkleProof {
        leaf_index: index,
        total_leaves: base.len(),
        steps,
    })
}

/// Builds a [`MerkleProof`] proving inclusion of `leaves[index]` in the Merkle tree whose root
/// is computed by [`compute_merkle_root_sha384`].
pub fn compute_merkle_proof(leaves: &[[u8; 48]], index: usize) -> Result<MerkleProof> {
    if leaves.is_empty() {
        bail!("cannot compute Merkle proof for empty leaf list");
    }
    if index >= leaves.len() {
        bail!(
            "Merkle proof leaf index {} out of bounds for {} leaves",
            index,
            leaves.len()
        );
    }
    let levels = build_merkle_levels(leaves.to_vec());
    merkle_proof_from_levels(&levels, index)
}

/// Verifies a [`MerkleProof`] for `leaf` against `expected_root`.
///
/// Enforces exact tree geometry implied by `(proof.leaf_index, proof.total_leaves)` — including
/// expected step count, exact `sibling_is_left` orientation at every level, and canonical
/// 96-char lowercase hex encoding of every sibling digest.
pub fn verify_merkle_proof(leaf: &[u8; 48], proof: &MerkleProof, expected_root: &[u8; 48]) -> bool {
    if proof.total_leaves == 0 || proof.leaf_index >= proof.total_leaves {
        return false;
    }

    let mut current = *leaf;
    let mut cur_len = proof.total_leaves;
    let mut cur_idx = proof.leaf_index;
    let mut step_cursor = 0usize;

    while cur_len > 1 {
        if cur_idx % 2 == 1 {
            let Some(step) = proof.steps.get(step_cursor) else {
                return false;
            };
            if !step.sibling_is_left {
                return false;
            }
            let Ok(sibling) = decode_sha384_hex(&step.sibling_sha384_hex) else {
                return false;
            };
            current = hash_merkle_node(&sibling, &current);
            step_cursor += 1;
        } else if cur_idx + 1 < cur_len {
            let Some(step) = proof.steps.get(step_cursor) else {
                return false;
            };
            if step.sibling_is_left {
                return false;
            }
            let Ok(sibling) = decode_sha384_hex(&step.sibling_sha384_hex) else {
                return false;
            };
            current = hash_merkle_node(&current, &sibling);
            step_cursor += 1;
        }
        // Else: lone odd rightmost node promoted without consuming a proof step.
        cur_idx /= 2;
        cur_len = cur_len.div_ceil(2);
    }

    if step_cursor != proof.steps.len() {
        return false;
    }

    bool::from(current.ct_eq(expected_root))
}

// ============================================================================
// 4. NoldorSummaryReceipt & Dual-PQ SignedSummaryReceipt
// ============================================================================

/// Zero-retention CNSA 2.0 session summary receipt payload (`noldor-cnsa2-summary-v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoldorSummaryReceipt {
    pub protocol: String,
    pub noldor_version: String,
    pub assurance_tier: AssuranceTier,
    pub host: String,
    pub conn_id: u64,
    pub timestamp_start_utc: String,
    pub timestamp_end_utc: String,
    pub tls_version: String,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub base_ot: String,
    pub signature_scheme: String,
    pub server_cert_leaf_sha384: String,
    pub turns_count: usize,
    pub models_used: Vec<String>,
    pub min_reasoning_effort: Option<String>,
    pub policy_verified: bool,
    pub strict_anti_forcing_ok: bool,
    pub pure_single_user_turn: bool,
    pub all_turns_completed_2xx: bool,
    pub had_session_abort_or_error: bool,
    pub chain_verified: bool,
    pub anti_body_tamper_ok: bool,
    /// [R7-N-H1] Explicit provenance mode of `anti_body_tamper_ok`:
    /// - `Some("preventive-zk")` ([`BODY_INTEGRITY_MODE_PREVENTIVE_ZK`]): Verifier-enforced
    ///   preventive QS-1 body ZK on every turn/control frame (`strict_body_zk_all_turns == Some(true)`).
    /// - `Some("relay-attested-close-audit")` ([`BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT`]):
    ///   fast-body close-time `Z`-disclosure acknowledged by the Relay (`strict_body_zk_all_turns == Some(false)`).
    /// - `None`: legacy summary receipt predating this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anti_body_tamper_mode: Option<String>,
    /// Explicitly distinguishes sessions where EVERY turn/control frame used preventive QS-1 body
    /// ZK (`Some(true)`) from sessions that used fast-body close-time `Z`-disclosure (`Some(false)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict_body_zk_all_turns: Option<bool>,
    /// [R6-N-M10] Explicitly records whether any tool definitions or tool calls were observed
    /// during the session (`Some(false)` = zero tools; `Some(true)` = tools present, incompatible
    /// with `AssuranceTier::PureInference`; `None` = legacy summary receipt predating this field).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools_seen: Option<bool>,
    pub commit_before_decrypt: bool,
    pub verifier_require_commit_before_decrypt: bool,
    pub zero_retention: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_nullifier_sha384: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nullifier_source: Option<String>,
    pub initial_prompt_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_prompt_text: Option<String>,
    pub final_output_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_output_text: Option<String>,
    pub transcript_merkle_root_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_commit_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tee_attestation: Option<crate::tee::TeeAttestationBundle>,
    /// Observed invocations and results, independent of advertised tool definitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls_seen: Option<bool>,
    /// Only for opted-in audio requests, including handoffs and text follow-ups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_request: Option<crate::audio_request::AudioRequest>,
    /// Opt-in single-use prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_inputs: Option<crate::audio_request::PromptInputs>,
    /// Verified Gemini checkpoint resumptions, included in the physical leaf count.
    /// Absent for ordinary sessions to preserve existing signed bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_continuations: Option<usize>,
    /// Canonical SHA-384 digest of verifier-certified review tool steps
    /// (`[{"call":...,"outputSha384":...},...]`) executed within a `paper-review-v3:` session.
    /// Absent for non-review sessions to preserve existing signed bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_tools_sha384: Option<String>,
}

/// [`NoldorSummaryReceipt`] signed with BOTH `ML-DSA-87` (FIPS 204) AND `SLH-DSA-SHA2-256f`
/// (FIPS 205) over `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(&payload)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedSummaryReceipt {
    pub payload: NoldorSummaryReceipt,
    pub verifier_pubkey: PqDualVerifyingKey,
    pub mldsa87_sig_hex: String,
    pub slhdsa_sha2_256f_sig_hex: String,
}

/// Verified cryptographic outputs returned by [`SignedSummaryReceipt::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSummaryReceipt {
    pub verifier_fingerprint_sha384: String,
    pub merkle_root_sha384: [u8; 48],
}

impl VerifiedSummaryReceipt {
    /// Returns `merkle_root_sha384` formatted as 96 lowercase hex characters.
    pub fn merkle_root_sha384_hex(&self) -> String {
        hex::encode(self.merkle_root_sha384)
    }
}

impl SignedSummaryReceipt {
    /// Produces the domain-separated canonical signing input:
    /// `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(payload)`.
    pub fn canonical_signing_bytes(payload: &NoldorSummaryReceipt) -> Result<Vec<u8>> {
        let json = serde_json::to_vec(payload)
            .context("serialize canonical NoldorSummaryReceipt JSON")?;
        let mut msg = Vec::with_capacity(SUMMARY_RECEIPT_SIG_DOMAIN.len() + json.len());
        msg.extend_from_slice(SUMMARY_RECEIPT_SIG_DOMAIN);
        msg.extend_from_slice(&json);
        Ok(msg)
    }

    /// Signs `payload` with BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f` under
    /// [`SUMMARY_RECEIPT_SIG_DOMAIN`].
    pub fn sign(payload: NoldorSummaryReceipt, keypair: &PqDualKeypair) -> Result<Self> {
        let msg = Self::canonical_signing_bytes(&payload)?;
        let sig = keypair.sign(&msg)?;
        Ok(Self {
            payload,
            verifier_pubkey: keypair.verifying_key(),
            mldsa87_sig_hex: sig.mldsa87_sig_hex,
            slhdsa_sha2_256f_sig_hex: sig.slhdsa_sha2_256f_sig_hex,
        })
    }

    /// Verifies cryptographic signatures and structural digest bindings ONLY (without enforcing
    /// session-completeness or assurance-tier invariants):
    /// 1. `payload.protocol == SUMMARY_RECEIPT_PROTOCOL`.
    /// 2. Pinned `expected_vk` equality (if `Some`).
    /// 3. BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f` signatures over
    ///    `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(&payload)`.
    /// 4. Valid canonical 96-hex `transcript_merkle_root_sha384`, `initial_prompt_sha384` (and
    ///    exact match with `initial_prompt_text` if `Some`), `final_output_sha384` (and exact
    ///    match with `final_output_text` if `Some`), `server_cert_leaf_sha384`, optional
    ///    `account_nullifier_sha384` (if `Some`), and optional
    ///    `tee_attestation.validate_well_formed()` (if `Some`).
    pub fn verify_signature_and_digests_only(
        &self,
        expected_vk: Option<&PqDualVerifyingKey>,
    ) -> Result<VerifiedSummaryReceipt> {
        if self.payload.protocol != SUMMARY_RECEIPT_PROTOCOL {
            bail!(
                "unsupported summary receipt protocol {:?} (expected {:?})",
                self.payload.protocol,
                SUMMARY_RECEIPT_PROTOCOL
            );
        }

        if let Some(exp) = expected_vk
            && &self.verifier_pubkey != exp
        {
            bail!(
                "verifier dual-PQ public key mismatch: summary receipt fingerprint={} expected={}",
                self.verifier_pubkey.fingerprint_sha384_hex(),
                exp.fingerprint_sha384_hex()
            );
        }

        let msg = Self::canonical_signing_bytes(&self.payload)?;
        let sig = PqDualSignature {
            mldsa87_sig_hex: self.mldsa87_sig_hex.clone(),
            slhdsa_sha2_256f_sig_hex: self.slhdsa_sha2_256f_sig_hex.clone(),
        };
        self.verifier_pubkey
            .verify(&msg, &sig)
            .context("dual post-quantum summary receipt signature verification failed")?;

        let merkle_root_sha384 = decode_sha384_hex(&self.payload.transcript_merkle_root_sha384)
            .context("invalid transcript_merkle_root_sha384 in summary receipt")?;

        if let Some(count) = self.payload.gemini_continuations
            && (count == 0 || count >= self.payload.turns_count
                || !matches!(self.payload.host.as_str(), "daily-cloudcode-pa.googleapis.com" | "cloudcode-pa.googleapis.com")
                || self.payload.models_used != [crate::gemini::MODEL]
                || !self.payload.commit_before_decrypt || self.payload.pure_single_user_turn)
        {
            bail!("invalid Gemini continuation evidence");
        }
        let task = self.payload.task_id.as_deref();
        if let Some(ref tools_digest) = self.payload.review_tools_sha384 {
            if !crate::review_tools::is_review_task(task)
                || self.payload.audio_request.is_some()
                || self.payload.prompt_inputs.is_some()
                || self.payload.tool_calls_seen == Some(true)
                || !self.payload.commit_before_decrypt
                || !self.payload.chain_verified
                || !self.payload.strict_anti_forcing_ok
                || !self.payload.all_turns_completed_2xx
                || self.payload.had_session_abort_or_error
                || self.payload.account_nullifier_sha384.is_none()
            {
                bail!("inconsistent review tools summary");
            }
            decode_sha384_hex(tools_digest).context("invalid review_tools_sha384 digest")?;
        } else if task.is_some_and(|id| id.starts_with(crate::review_tools::REVIEW_TASK_PREFIX)) {
            bail!("missing review_tools_sha384 for paper-review-v3 task");
        }
        if let Some(inputs) = &self.payload.prompt_inputs {
            if !crate::audio_request::is_prompt(task) || self.payload.audio_request.is_some()
                || !inputs.single_use || !(1..=2).contains(&inputs.attachments.len())
                || self.payload.host != "chatgpt.com" || self.payload.pure_single_user_turn
                || self.payload.turns_count != 1 || self.payload.account_nullifier_sha384.is_none()
            {
                bail!("inconsistent single-use prompt summary");
            }
            decode_sha384_hex(&inputs.context_sha384).context("invalid prompt context digest")?;
            for attachment in &inputs.attachments {
                if attachment.media_type != "audio/mpeg" || attachment.bytes == 0 {
                    bail!("invalid prompt attachment");
                }
                decode_sha384_hex(&attachment.sha384).context("invalid prompt attachment digest")?;
            }
        } else if task.is_some_and(|id| id.starts_with("prompt-v1:")) {
            bail!("missing single-use prompt inputs");
        }
        if let Some(audio) = &self.payload.audio_request {
            let task = self.payload.task_id.as_deref();
            let shape_ok = if let Some(handoff) = &audio.handoff {
                decode_sha384_hex(&handoff.first_output_sha384).context("invalid first answer digest")?;
                decode_sha384_hex(&handoff.audio_prompt_sha384).context("invalid audio prompt digest")?;
                if let Some(last) = &handoff.follow_up {
                    decode_sha384_hex(&last.context_sha384).context("invalid continuation context digest")?;
                    decode_sha384_hex(&last.audio_output_sha384).context("invalid audio answer digest")?;
                    decode_sha384_hex(&last.prompt_sha384).context("invalid follow-up prompt digest")?;
                    if let Some(next) = &last.continuation {
                        decode_sha384_hex(&next.output_sha384).context("invalid follow-up answer digest")?;
                        decode_sha384_hex(&next.prompt_sha384).context("invalid continuation prompt digest")?;
                        self.payload.turns_count == 4 && self.payload.chain_verified
                            && crate::audio_request::has_continuation(task)
                    } else {
                        self.payload.turns_count == 3 && self.payload.chain_verified
                            && task.is_some_and(|id| id.starts_with("audio-v3:"))
                    }
                } else {
                    self.payload.turns_count == 2 && crate::audio_request::is_handoff(task)
                }
            } else {
                self.payload.turns_count == 1 && task.is_some_and(|t| t.starts_with("audio-v1:"))
            };
            if !shape_ok || self.payload.host != "chatgpt.com" || self.payload.pure_single_user_turn {
                bail!("inconsistent audio request summary");
            }
            decode_sha384_hex(&audio.context_sha384).context("invalid audio context digest")?;
            decode_sha384_hex(&audio.audio_sha384).context("invalid audio digest")?;
        }
        decode_sha384_hex(&self.payload.initial_prompt_sha384)
            .context("invalid initial_prompt_sha384 in summary receipt")?;
        if let Some(prompt_text) = &self.payload.initial_prompt_text {
            let actual = hex::encode(sha384_bytes(prompt_text.as_bytes()));
            if actual != self.payload.initial_prompt_sha384 {
                bail!(
                    "initial_prompt_text SHA-384 mismatch: computed {} != receipt {}",
                    actual,
                    self.payload.initial_prompt_sha384
                );
            }
        }

        decode_sha384_hex(&self.payload.final_output_sha384)
            .context("invalid final_output_sha384 in summary receipt")?;
        if let Some(output_text) = &self.payload.final_output_text {
            let actual = hex::encode(sha384_bytes(output_text.as_bytes()));
            if actual != self.payload.final_output_sha384 {
                bail!(
                    "final_output_text SHA-384 mismatch: computed {} != receipt {}",
                    actual,
                    self.payload.final_output_sha384
                );
            }
        }

        decode_sha384_hex(&self.payload.server_cert_leaf_sha384)
            .context("invalid server_cert_leaf_sha384 in summary receipt")?;

        if let Some(nullifier) = &self.payload.account_nullifier_sha384 {
            decode_sha384_hex(nullifier)
                .context("invalid account_nullifier_sha384 in summary receipt")?;
        }

        if let Some(tee) = &self.payload.tee_attestation {
            tee.validate_well_formed()
                .context("invalid tee_attestation in summary receipt")?;
        }

        Ok(VerifiedSummaryReceipt {
            verifier_fingerprint_sha384: self.verifier_pubkey.fingerprint_sha384_hex(),
            merkle_root_sha384,
        })
    }

    /// Strictly verifies a [`SignedSummaryReceipt`], failing closed on any cryptographic,
    /// structural, integrity, or assurance-tier inconsistency:
    /// 1. All checks in [`Self::verify_signature_and_digests_only`].
    /// 2. `1 <= turns_count <= MAX_SUMMARY_TURNS`, `anti_body_tamper_ok == true`,
    ///    consistent `anti_body_tamper_mode` (when present), `chain_verified == true`.
    /// 3. Strict validation of any present `task_id` before nullifier/tier consistency checks.
    /// 4. Tier consistency invariants for `PureInference` and `PinnedSandbox`.
    pub fn verify(
        &self,
        expected_vk: Option<&PqDualVerifyingKey>,
    ) -> Result<VerifiedSummaryReceipt> {
        let verified = self.verify_signature_and_digests_only(expected_vk)?;

        if self.payload.turns_count == 0 {
            bail!("summary receipt attests 0 turns (turns_count must be >= 1)");
        }
        // [R7-N-L3] Enforce MAX_SUMMARY_TURNS on the summary receipt itself.
        if self.payload.turns_count > MAX_SUMMARY_TURNS {
            bail!(
                "summary receipt attests {} turns, exceeding maximum allowed ({MAX_SUMMARY_TURNS})",
                self.payload.turns_count
            );
        }
        if !self.payload.anti_body_tamper_ok {
            bail!("summary receipt failed anti-body-tamper check (anti_body_tamper_ok=false)");
        }
        // [R7-N-H1] Enforce strict consistency between `anti_body_tamper_mode` (when present),
        // `strict_body_zk_all_turns`, and `anti_body_tamper_ok`. Legacy receipts with `None` remain
        // backward-compatible.
        if let Some(mode) = self.payload.anti_body_tamper_mode.as_deref() {
            match mode {
                BODY_INTEGRITY_MODE_PREVENTIVE_ZK => {
                    if self.payload.strict_body_zk_all_turns != Some(true)
                        || !self.payload.anti_body_tamper_ok
                    {
                        bail!(
                            "summary receipt declares anti_body_tamper_mode={mode:?} but \
                             strict_body_zk_all_turns={:?}, anti_body_tamper_ok={} \
                             (requires strict_body_zk_all_turns=Some(true) and anti_body_tamper_ok=true)",
                            self.payload.strict_body_zk_all_turns,
                            self.payload.anti_body_tamper_ok
                        );
                    }
                }
                BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT => {
                    if self.payload.strict_body_zk_all_turns != Some(false)
                        || !self.payload.anti_body_tamper_ok
                    {
                        bail!(
                            "summary receipt declares anti_body_tamper_mode={mode:?} but \
                             strict_body_zk_all_turns={:?}, anti_body_tamper_ok={} \
                             (requires strict_body_zk_all_turns=Some(false) and anti_body_tamper_ok=true)",
                            self.payload.strict_body_zk_all_turns,
                            self.payload.anti_body_tamper_ok
                        );
                    }
                }
                other => {
                    bail!(
                        "summary receipt has unrecognized anti_body_tamper_mode {:?} \
                         (expected {:?} or {:?})",
                        other,
                        BODY_INTEGRITY_MODE_PREVENTIVE_ZK,
                        BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT
                    );
                }
            }
        }
        if !self.payload.chain_verified {
            bail!("summary receipt failed transcript chain check (chain_verified=false)");
        }
        // [R7-N-L2 + R8-NS-L13] Strictly validate ANY present `task_id` (rejecting empty,
        // whitespace, control-char, non-ASCII, or >128-byte values via unified `validate_task_id`)
        // BEFORE checking nullifier and tier task-to-nullifier requirements so a malformed
        // `task_id` can never evade tier checks or diverge from live protocol validation.
        if let Some(tid) = self.payload.task_id.as_deref() {
            validate_summary_task_id(tid)?;
        }
        if self.payload.account_nullifier_sha384.is_some()
            && (self.payload.task_id.is_none()
                || self
                    .payload
                    .nullifier_source
                    .as_deref()
                    .is_none_or(|s| s.trim().is_empty()))
        {
            bail!(
                "summary receipt includes account_nullifier_sha384 without required task_id and nullifier_source"
            );
        }
        // [R6-N-L6] Reject orphaned nullifier_source when account_nullifier_sha384 is absent.
        if self.payload.account_nullifier_sha384.is_none()
            && self.payload.nullifier_source.is_some()
        {
            bail!(
                "summary receipt includes orphaned nullifier_source ({:?}) without account_nullifier_sha384",
                self.payload.nullifier_source
            );
        }

        if self.payload.tools_seen == Some(false) && self.payload.tool_calls_seen == Some(true) {
            bail!("summary receipt contains contradictory tool activity claims");
        }
        let has_task_id = self.payload.task_id.is_some();

        match self.payload.assurance_tier {
            AssuranceTier::PureInference => {
                // [R6-N-M10] PureInference forbids any tool definitions or tool calls.
                if self.payload.tools_seen == Some(true)
                    || self.payload.tool_calls_seen == Some(true)
                {
                    bail!("summary receipt claims PureInference tier but records tools_seen=true");
                }
                // [R6-N-L6] Task-bound PureInference sessions require an account_nullifier_sha384.
                if has_task_id && self.payload.account_nullifier_sha384.is_none() {
                    bail!(
                        "summary receipt claims PureInference tier with task_id {:?} but is missing required account_nullifier_sha384",
                        self.payload.task_id
                    );
                }
                let pure_ok = self.payload.turns_count == 1
                    && self.payload.strict_anti_forcing_ok
                    && self.payload.pure_single_user_turn
                    && self.payload.all_turns_completed_2xx
                    && !self.payload.had_session_abort_or_error
                    && crate::policy::is_known_llm_host(&self.payload.host);
                if !pure_ok {
                    bail!(
                        "summary receipt claims PureInference tier but violates tier invariants \
                         (turns_count={}, strict_anti_forcing_ok={}, pure_single_user_turn={}, \
                         all_turns_completed_2xx={}, had_session_abort_or_error={}, host={:?})",
                        self.payload.turns_count,
                        self.payload.strict_anti_forcing_ok,
                        self.payload.pure_single_user_turn,
                        self.payload.all_turns_completed_2xx,
                        self.payload.had_session_abort_or_error,
                        self.payload.host,
                    );
                }
            }
            AssuranceTier::PinnedSandbox => {
                // [R6-N-L6] Task-bound PinnedSandbox sessions require an account_nullifier_sha384.
                if has_task_id && self.payload.account_nullifier_sha384.is_none() {
                    bail!(
                        "summary receipt claims PinnedSandbox tier with task_id {:?} but is missing required account_nullifier_sha384",
                        self.payload.task_id
                    );
                }
                let pinned_ok = self.payload.strict_anti_forcing_ok
                    && self.payload.all_turns_completed_2xx
                    && !self.payload.had_session_abort_or_error
                    && crate::policy::is_known_llm_host(&self.payload.host)
                    && self
                        .payload
                        .repo_commit_sha
                        .as_deref()
                        .is_some_and(is_valid_repo_commit_or_digest);
                if !pinned_ok {
                    bail!(
                        "summary receipt claims PinnedSandbox tier but violates tier invariants \
                         (strict_anti_forcing_ok={}, all_turns_completed_2xx={}, \
                         had_session_abort_or_error={}, host={:?}, repo_commit_sha={:?})",
                        self.payload.strict_anti_forcing_ok,
                        self.payload.all_turns_completed_2xx,
                        self.payload.had_session_abort_or_error,
                        self.payload.host,
                        self.payload.repo_commit_sha,
                    );
                }
            }
            AssuranceTier::ApiProvenance => {}
        }

        Ok(verified)
    }
}

// ============================================================================
// 5. Client-Held Encrypted Audit Log (audit.enc / audit.key) & Selective Reveal
// ============================================================================

/// Single attested turn stored inside a Prover-held encrypted [`LocalAuditArchive`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAuditTurnEntry {
    pub leaf: TurnLeafRecord,
    pub request_body_encoding: String,
    pub request_body_zstd_b64: String,
    pub response_body_zstd_b64: String,
}

/// Prover-held local audit archive encrypted at rest into `audit.enc` under `audit.key`.
///
/// [R8-NS-M11] Enforces [`MAX_SUMMARY_TURNS`] during deserialization before allocating entries
/// beyond the cap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAuditArchive {
    pub version: u32,
    pub host: String,
    pub conn_id: u64,
    #[serde(deserialize_with = "deserialize_bounded_local_audit_turns")]
    pub turns: Vec<LocalAuditTurnEntry>,
}

/// Generates a fresh 256-bit `AES-256-GCM` audit archive key from the OS CSPRNG.
pub fn generate_audit_key() -> Result<Zeroizing<[u8; 32]>> {
    let mut key = Zeroizing::new([0u8; 32]);
    SystemRandom::new()
        .fill(key.as_mut())
        .map_err(|_| anyhow!("OS CSPRNG failed for audit archive key generation"))?;
    Ok(key)
}

/// [R7-N-M9] Zeroizing streaming `io::Write` sink that aborts immediately if writing would exceed
/// `max_bytes`, preventing unbounded temporary JSON buffer allocation before size enforcement.
struct CappedVecWriter {
    exceeded: bool,
    buf: Zeroizing<Vec<u8>>,
    max_bytes: usize,
}

impl CappedVecWriter {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Zeroizing::new(Vec::new()),
            exceeded: false,
            max_bytes,
        }
    }

    fn into_inner(self) -> Zeroizing<Vec<u8>> {
        self.buf
    }
}

impl io::Write for CappedVecWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() > self.max_bytes.saturating_sub(self.buf.len()) {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "serialized JSON size exceeds maximum allowed {} bytes",
                    self.max_bytes
                ),
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn serialize_archive_json_capped(
    archive: &LocalAuditArchive,
    max_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut writer = CappedVecWriter::new(max_bytes);
    serde_json::to_writer(&mut writer, archive).map_err(|err| {
        if err.is_io() {
            anyhow!(
                "LocalAuditArchive serialized JSON size exceeds maximum allowed {max_bytes} bytes: {err}"
            )
        } else {
            anyhow!(err).context("serialize LocalAuditArchive JSON")
        }
    })?;
    Ok(writer.into_inner())
}

/// [R7-N-M8 + R9-NS-L2] Shared `TurnLeafRecord` field-bound validator enforcing the exact same
/// bounds used by [`TurnLeafRecord`] deserialization (`MAX_LEAF_REQUEST_LINE_BYTES`,
/// `MAX_CANONICAL_MODEL_FIELD_LEN`, `MAX_REASONING_EFFORT_FIELD_LEN`, `MAX_HEX_DIGEST_FIELD_LEN`)
/// plus canonical 96-char lowercase SHA-384 hex format for all three digest fields.
fn validate_turn_leaf_record(leaf: &TurnLeafRecord) -> Result<()> {
    if leaf.request_line.len() > MAX_LEAF_REQUEST_LINE_BYTES {
        bail!(
            "TurnLeafRecord turn_index {} request_line length ({} bytes) exceeds maximum allowed ({MAX_LEAF_REQUEST_LINE_BYTES} bytes)",
            leaf.turn_index,
            leaf.request_line.len()
        );
    }
    if leaf.canonical_model.len() > MAX_CANONICAL_MODEL_FIELD_LEN {
        bail!(
            "TurnLeafRecord turn_index {} canonical_model length ({} bytes) exceeds maximum allowed ({MAX_CANONICAL_MODEL_FIELD_LEN} bytes)",
            leaf.turn_index,
            leaf.canonical_model.len()
        );
    }
    if leaf.reasoning_effort.len() > MAX_REASONING_EFFORT_FIELD_LEN {
        bail!(
            "TurnLeafRecord turn_index {} reasoning_effort length ({} bytes) exceeds maximum allowed ({MAX_REASONING_EFFORT_FIELD_LEN} bytes)",
            leaf.turn_index,
            leaf.reasoning_effort.len()
        );
    }
    for (field_name, digest_hex) in [
        ("request_body_sha384", leaf.request_body_sha384.as_str()),
        ("response_body_sha384", leaf.response_body_sha384.as_str()),
        (
            "tool_calls_digest_sha384",
            leaf.tool_calls_digest_sha384.as_str(),
        ),
    ] {
        if digest_hex.len() > MAX_HEX_DIGEST_FIELD_LEN {
            bail!(
                "TurnLeafRecord turn_index {} {field_name} length ({} bytes) exceeds maximum allowed ({MAX_HEX_DIGEST_FIELD_LEN} bytes)",
                leaf.turn_index,
                digest_hex.len()
            );
        }
        decode_sha384_hex(digest_hex).with_context(|| {
            format!(
                "TurnLeafRecord turn_index {} has invalid {field_name}",
                leaf.turn_index
            )
        })?;
    }
    Ok(())
}

impl LocalAuditArchive {
    /// Apply the reader's metadata limits even when the archive was built in memory.
    fn validate_metadata(&self) -> Result<()> {
        if self.version != LOCAL_AUDIT_ARCHIVE_VERSION {
            bail!(
                "unsupported LocalAuditArchive version {} (expected {})",
                self.version,
                LOCAL_AUDIT_ARCHIVE_VERSION
            );
        }
        if self.turns.len() > MAX_SUMMARY_TURNS {
            bail!(
                "LocalAuditArchive turn count {} exceeds maximum allowed ({MAX_SUMMARY_TURNS})",
                self.turns.len()
            );
        }
        for entry in &self.turns {
            validate_turn_leaf_record(&entry.leaf)?;
        }
        Ok(())
    }
}

/// Encrypts `archive` into `AUDIT_ENC_MAGIC || nonce_12B || AES-256-GCM(key, nonce, zstd(json), aad=AUDIT_ENC_AAD)`.
///
/// [R7-N-M8 + R7-N-M9 + R9-NS-L2] Validates every [`TurnLeafRecord`] field against the exact same
/// bounds enforced by [`decrypt_audit_archive`] and streams JSON serialization through a zeroizing
/// [`CappedVecWriter`] bounded by [`MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES`] (128 MiB) so oversized
/// archives fail immediately without allocating an unbounded intermediate buffer.
pub fn encrypt_audit_archive(archive: &LocalAuditArchive, key: &[u8; 32]) -> Result<Vec<u8>> {
    archive.validate_metadata()?;
    let json = serialize_archive_json_capped(archive, MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES)?;
    let compressed = Zeroizing::new(
        zstd::encode_all(json.as_slice(), 3).context("zstd compress LocalAuditArchive")?,
    );
    drop(json);

    let mut nonce_bytes = [0u8; AES_GCM_NONCE_LEN];
    SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(|_| anyhow!("OS CSPRNG failed for audit archive AES-GCM nonce"))?;

    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce_bytes),
            Payload {
                msg: compressed.as_slice(),
                aad: AUDIT_ENC_AAD,
            },
        )
        .map_err(|_| anyhow!("AES-256-GCM encryption of LocalAuditArchive failed"))?;

    let total_len = AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + ciphertext.len();
    if total_len > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit archive size {} exceeds maximum allowed {} bytes",
            total_len,
            MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES
        );
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(AUDIT_ENC_MAGIC);
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Authenticates and decrypts an `audit.enc` payload into a [`LocalAuditArchive`], enforcing
/// ciphertext size bounds (`<= MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES`), magic-header verification,
/// `AES-256-GCM` tag + AAD verification, and bounded `zstd` decompression (`<= 128 MiB`).
pub fn decrypt_audit_archive(ciphertext: &[u8], key: &[u8; 32]) -> Result<LocalAuditArchive> {
    if ciphertext.len() > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit archive too large: {} bytes (maximum {MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES} bytes)",
            ciphertext.len()
        );
    }

    let min_len = AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + AES_GCM_TAG_LEN;
    if ciphertext.len() < min_len {
        bail!(
            "encrypted audit archive too short: {} bytes (minimum {min_len} bytes)",
            ciphertext.len()
        );
    }

    if &ciphertext[..AUDIT_ENC_MAGIC.len()] != AUDIT_ENC_MAGIC {
        bail!("invalid encrypted audit archive magic header");
    }

    let nonce_start = AUDIT_ENC_MAGIC.len();
    let ct_start = nonce_start + AES_GCM_NONCE_LEN;
    let nonce_bytes = &ciphertext[nonce_start..ct_start];
    let ct_and_tag = &ciphertext[ct_start..];

    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let compressed = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(nonce_bytes),
                Payload {
                    msg: ct_and_tag,
                    aad: AUDIT_ENC_AAD,
                },
            )
            .map_err(|_| {
                anyhow!("AES-256-GCM authentication/decryption failed for encrypted audit archive")
            })?,
    );

    if let Some(declared) = zstd_declared_frame_content_size(compressed.as_slice())
        && declared > MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES as u64
    {
        bail!(
            "encrypted audit archive zstd frame header declares {declared} bytes, exceeding maximum allowed ({MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES} bytes)"
        );
    }

    let json = Zeroizing::new(
        zstd_decode_bounded(compressed.as_slice(), MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES)
            .context("bounded zstd decode encrypted audit archive")?,
    );

    let archive: LocalAuditArchive = serde_json::from_slice(json.as_slice())
        .context("deserialize LocalAuditArchive JSON")?;
    archive.validate_metadata()?;
    Ok(archive)
}

/// Generates a fresh 256-bit key, encrypts `archive` into `enc_path`, and writes the hex-encoded
/// key to `key_path`, enforcing restrictive `0o600` permissions (and symlink refusal) on BOTH
/// files on Unix.
///
/// [R6-N-H4] Stages and `fsync`s BOTH temporary files BEFORE touching either destination, creates
/// a private `0o700` backup generation directory (preserving any pre-existing `enc_path`/`key_path`
/// on disk via hard-link or safe copy+fsync) and `fsync`s it before renaming, restores the previous
/// generation if any rename or directory `fsync` fails, and removes the backup directory ONLY after
/// both renames and directory `fsync`s succeed.
pub fn write_encrypted_audit_files(
    archive: &LocalAuditArchive,
    enc_path: &Path,
    key_path: &Path,
) -> Result<()> {
    write_encrypted_audit_files_inner(
        archive,
        enc_path,
        key_path,
        GenerationFault::None,
    )
}

fn write_encrypted_audit_files_inner(
    archive: &LocalAuditArchive,
    enc_path: &Path,
    key_path: &Path,
    fault: GenerationFault,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = fault;
        let _ = (archive, key_path);
        Err(unsupported_non_unix_private_write_err(
            enc_path,
            "write encrypted audit files",
        ))
    }

    #[cfg(unix)]
    {
        if paths_refer_to_same_target(enc_path, key_path)? {
            bail!(
                "encrypted audit archive path and key path must be distinct: {} vs {}",
                enc_path.display(),
                key_path.display()
            );
        }

        validate_private_write_target(enc_path, "encrypted audit archive")?;
        validate_private_write_target(key_path, "audit archive key")?;

        let key = generate_audit_key()?;
        let ciphertext = encrypt_audit_archive(archive, &key)?;

        // Format the 64-char lowercase hex key + '\n' directly into a stack Zeroizing<[u8; 65]>
        // buffer with zero unzeroized temporary String allocations.
        const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
        let mut key_hex_line = Zeroizing::new([0u8; 65]);
        for (i, &byte) in key.iter().enumerate() {
            key_hex_line[i * 2] = HEX_LOWER[(byte >> 4) as usize];
            key_hex_line[i * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
        }
        key_hex_line[64] = b'\n';

        let backup_parent = match enc_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let key_parent = match key_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let write_lock_path = standalone_audit_lock_path(enc_path)?;
        let tx_path = standalone_audit_tx_path(enc_path)?;
        for &(target_path, target_label) in &[
            (enc_path, "encrypted audit archive"),
            (key_path, "audit archive key"),
        ] {
            for &(sidecar_path, sidecar_label) in &[
                (write_lock_path.as_path(), "bundle lock"),
                (tx_path.as_path(), "standalone audit transaction marker"),
            ] {
                if paths_refer_to_same_target(target_path, sidecar_path)? {
                    bail!(
                        "{target_label} path {} collides with internal {sidecar_label} sidecar path {}",
                        target_path.display(),
                        sidecar_path.display()
                    );
                }
            }
        }
        // [R10-NS-M9] Durably create BOTH `enc_path.parent()` and `key_path.parent()` (when distinct)
        // BEFORE acquiring the writer lock or staging any temp files so a newly created separate key
        // directory always has its containing-parent fsync durability barrier established.
        create_dir_all_private_durable(backup_parent).with_context(|| {
            format!(
                "failed to durably create output directory {}",
                backup_parent.display()
            )
        })?;
        if !dirs_match_platform(backup_parent, key_parent) {
            create_dir_all_private_durable(key_parent).with_context(|| {
                format!(
                    "failed to durably create audit archive key directory {}",
                    key_parent.display()
                )
            })?;
        }
        // [R10-NS-M8 + R11-NS-M7/M8 + R12-NS-M3] Acquire exclusive standalone lock matching direct
        // bundle readers AND bundle publishers, re-verify neither destination nor tx marker aliases
        // the live opened lock inode, then recover any interrupted prior transaction marker before
        // staging or installing the new `(enc_path, key_path)` pair.
        let write_lock = acquire_bundle_flock(&write_lock_path)?;
        ensure_paths_do_not_alias_held_locks(
            &[
                (enc_path, "encrypted audit archive"),
                (key_path, "audit archive key"),
                (tx_path.as_path(), "standalone audit transaction marker"),
            ],
            std::slice::from_ref(&write_lock),
        )?;
        recover_stale_standalone_audit_tx(&tx_path, backup_parent, enc_path, key_path, None)?;

        commit_generation_files_atomic_with_tx(
            backup_parent,
            &[
                (enc_path, &ciphertext, "encrypted audit archive"),
                (key_path, &key_hex_line[..], "audit archive key"),
            ],
            Some(StandaloneTxContext {
                tx_path: &tx_path,
                enc_idx: 0,
                key_idx: 1,
                summary_idx: None,
                superseded_gen_dir: None,
            }),
            fault,
        )
    }
}

/// [R6-N-H4 + R7-N-H2 + R7-N-M5 + R8-NS-M2 + R8-NS-M3 + R8-NS-M5 + R8-NS-M12] Atomically and
/// crash-safely persists a complete 3-file connection attestation bundle (`summary_path`, `enc_path`,
/// `key_path`) as a single immutable generation:
/// 1. Validates pairwise distinct, non-symlink regular targets sharing the same parent directory.
/// 2. On Unix, acquires an exclusive `flock` on the private `0o600` sidecar lock file returned by
///    [`generation_manifest_and_lock_paths`] (`out_dir/.<stem>.gen.lock`,
///    `O_CREAT|O_RDWR|O_NOFOLLOW|O_CLOEXEC`) so concurrent writers and locked readers serialize cleanly.
/// 3. Creates a private `0o700` immutable generation directory `.<stem>.gen-<pid>-<nonce>/`
///    containing `fsync`ed `0o600` copies of `summary.receipt.json`, `audit.enc`, and `audit.key`,
///    and `fsync`s both the generation directory and its containing parent directory.
/// 4. Atomically publishes ONE generation manifest `.<stem>.gen.json` (recording `generation_dir`
///    and SHA-384 digests of all three files) via temp-file + `fsync` + single atomic `rename` +
///    `fsync(manifest_dir)`. If the post-rename parent `fsync` fails after rename already occurred,
///    retains BOTH generations so readers never see a manifest pointing at missing files.
/// 5. Updates the compatibility top-level paths (`enc_path`, `key_path`, `summary_path`) with
///    private backup/rollback, preserving the backup directory and returning its path whenever
///    rollback or rollback directory `fsync` fails.
/// 6. ONLY AFTER step 5 succeeds, validates the superseded manifest's bundle identity and exact
///    generation directory name format, unlinks ONLY the three known artifact files, and removes
///    the directory with `remove_dir` (never `remove_dir_all`) so unexpected contents survive.
pub fn persist_summary_and_audit_bundle_atomic(
    out_dir: &Path,
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
    summary_json: &[u8],
    encrypted_audit_bytes: &[u8],
    audit_key_bytes: &[u8],
) -> Result<()> {
    persist_summary_and_audit_bundle_atomic_inner(
        out_dir,
        summary_path,
        enc_path,
        key_path,
        summary_json,
        encrypted_audit_bytes,
        audit_key_bytes,
        GenerationFault::None,
    )
}

/// [R8-NS-M3 + R8-NS-L14 + R10-NS-M6] Derives the atomic generation manifest path
/// (`..<stem>.gen.json`) and bundle lock path (`..<stem>.gen.lock`) sitting beside `summary_path`,
/// using the exact same filename convention shared by the publisher and locked readers (including
/// case-insensitive suffix stripping and on-disk basename resolution on macOS/Windows).
pub fn generation_manifest_and_lock_paths(summary_path: &Path) -> Option<(PathBuf, PathBuf)> {
    let (_, manifest_path, lock_path) = bundle_stem_and_sidecar_paths(summary_path).ok()?;
    Some((manifest_path, lock_path))
}

/// [R12-NS-M10] Extracts the canonical `(effective_gen_dir, stem)` when `summary_path` points to a
/// generation summary receipt (`.../.<stem>.gen-<pid>-<32hex>/summary.receipt.json`), resolving
/// actual on-disk directory-entry spellings and matching case-insensitively on case-insensitive
/// volumes so direct case-aliased paths (e.g. `SUMMARY.RECEIPT.JSON` inside `.CONN-1.GEN-...`)
/// still identify their immutable generation directory and sibling artifacts.
fn parse_gen_dir_and_stem_from_summary(summary_path: &Path) -> Option<(PathBuf, String)> {
    let raw_file_name = summary_path.file_name().and_then(|n| n.to_str())?;
    let gen_dir = summary_path.parent()?;
    if gen_dir.as_os_str().is_empty() {
        return None;
    }
    let raw_dir_name = gen_dir.file_name().and_then(|n| n.to_str())?;

    let gen_dir_cs = dir_is_case_sensitive(gen_dir);
    let actual_file_name =
        resolve_actual_entry_basename_with_case(summary_path, raw_file_name, gen_dir_cs)
            .unwrap_or_else(|| raw_file_name.to_string());
    let summary_matches = if gen_dir_cs {
        actual_file_name == GEN_SUMMARY_FILENAME
    } else {
        actual_file_name.eq_ignore_ascii_case(GEN_SUMMARY_FILENAME)
    };
    if !summary_matches {
        return None;
    }

    let gen_parent = gen_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_cs = dir_is_case_sensitive(gen_parent);
    let actual_dir_name =
        resolve_actual_entry_basename_with_case(gen_dir, raw_dir_name, parent_cs)
            .unwrap_or_else(|| raw_dir_name.to_string());
    let stem = extract_any_gen_dir_stem(&actual_dir_name, parent_cs)?;
    let effective_gen_dir = match gen_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(&actual_dir_name),
        _ => PathBuf::from(&actual_dir_name),
    };
    Some((effective_gen_dir, stem))
}

/// [R11-NS-M9 + R12-NS-M10] Returns all artifact paths (`summary.receipt.json`, `audit.enc`,
/// `audit.key`) belonging to the active immutable generation directory when `resolved_summary_path`
/// points to a generation-resolved summary receipt (`.../.<stem>.gen-<pid>-<32hex>/summary.receipt.json`),
/// including case-aliased spellings on case-insensitive volumes (e.g. `SUMMARY.RECEIPT.JSON`).
/// Returns an empty `Vec` for standalone non-generation summary paths.
pub fn generation_bundle_sibling_paths(resolved_summary_path: &Path) -> Vec<PathBuf> {
    let Some((gen_dir, _)) = parse_gen_dir_and_stem_from_summary(resolved_summary_path) else {
        return Vec::new();
    };
    vec![
        gen_dir.join(GEN_SUMMARY_FILENAME),
        gen_dir.join(GEN_ENC_FILENAME),
        gen_dir.join(GEN_KEY_FILENAME),
    ]
}

/// [R12-NS-M10] Collects ALL protected bundle paths associated with a summary/audit invocation across
/// BOTH:
/// 1. Direct-generation layout (`resolved_summary_path` or `supplied_summary_path` inside a
///    `.<stem>.gen-*` directory — including case aliases on case-insensitive volumes): protects
///    `summary.receipt.json`, `audit.enc` (+ `.{enc}.lock`, `.{enc}.tx.json`), `audit.key`, AND
///    the parent directory's `.<stem>.gen.json` manifest + `.<stem>.gen.lock` sidecars (plus any
///    compatibility/active-generation targets referenced by that manifest).
/// 2. Top-level compatibility layout: protects the supplied and resolved summary receipts,
///    `.<stem>.gen.json`, `.<stem>.gen.lock`, `audit.enc` (+ `.{enc}.lock`, `.{enc}.tx.json`),
///    `audit.key`, and the manifest's active generation directory siblings.
pub fn collect_bundle_protected_paths(
    supplied_summary_path: &Path,
    resolved_summary_path: &Path,
    audit_enc_path: Option<&Path>,
    audit_key_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut protected: Vec<PathBuf> = Vec::new();
    let push_unique = |out: &mut Vec<PathBuf>, p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    let push_enc_and_sidecars = |out: &mut Vec<PathBuf>, enc: &Path| {
        push_unique(out, enc.to_path_buf());
        if let Ok(lp) = standalone_audit_lock_path(enc) {
            push_unique(out, lp);
        }
        if let Ok(tp) = standalone_audit_tx_path(enc) {
            push_unique(out, tp);
        }
    };
    let inspect_manifest_targets = |out: &mut Vec<PathBuf>, manifest_path: &Path| {
        let Ok(raw) =
            read_bounded_regular_file_nofollow(manifest_path, MAX_BUNDLE_GEN_MANIFEST_BYTES)
        else {
            return;
        };
        let Ok(manifest) = serde_json::from_slice::<BundleGenerationManifest>(&raw) else {
            return;
        };
        let manifest_dir = manifest_path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Some(ref sname) = manifest.summary_file_name
            && is_safe_manifest_entry_basename(sname)
        {
            push_unique(out, manifest_dir.join(sname));
        }
        if let Some(ref ename) = manifest.enc_file_name
            && is_safe_manifest_entry_basename(ename)
        {
            push_enc_and_sidecars(out, &manifest_dir.join(ename));
        }
        if let Some(ref kname) = manifest.key_file_name
            && is_safe_manifest_entry_basename(kname)
        {
            push_unique(out, manifest_dir.join(kname));
        }
        if is_any_gen_dir_name(&manifest.generation_dir) {
            let active_gen = manifest_dir.join(&manifest.generation_dir);
            push_unique(out, active_gen.join(GEN_SUMMARY_FILENAME));
            push_enc_and_sidecars(out, &active_gen.join(GEN_ENC_FILENAME));
            push_unique(out, active_gen.join(GEN_KEY_FILENAME));
        }
    };

    push_unique(&mut protected, supplied_summary_path.to_path_buf());
    push_unique(&mut protected, resolved_summary_path.to_path_buf());
    if let Some(enc) = audit_enc_path {
        push_enc_and_sidecars(&mut protected, enc);
    }
    if let Some(key) = audit_key_path {
        push_unique(&mut protected, key.to_path_buf());
    }

    for summary_candidate in [supplied_summary_path, resolved_summary_path] {
        // Direct-generation layout (including case aliases like `.CONN-1.GEN-.../SUMMARY.RECEIPT.JSON`).
        if let Some((gen_dir, stem)) = parse_gen_dir_and_stem_from_summary(summary_candidate) {
            push_unique(&mut protected, gen_dir.join(GEN_SUMMARY_FILENAME));
            push_enc_and_sidecars(&mut protected, &gen_dir.join(GEN_ENC_FILENAME));
            push_unique(&mut protected, gen_dir.join(GEN_KEY_FILENAME));

            let parent_dir = gen_dir
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let parent_manifest = parent_dir.join(format!(".{stem}.gen.json"));
            let parent_lock = parent_dir.join(format!(".{stem}.gen.lock"));
            push_unique(&mut protected, parent_manifest.clone());
            push_unique(&mut protected, parent_lock);
            inspect_manifest_targets(&mut protected, &parent_manifest);
        }

        // Top-level compatibility layout sidecars & manifest-pinned targets.
        if let Some((manifest_path, lock_path)) =
            generation_manifest_and_lock_paths(summary_candidate)
        {
            push_unique(&mut protected, manifest_path.clone());
            push_unique(&mut protected, lock_path);
            inspect_manifest_targets(&mut protected, &manifest_path);
        }
    }

    protected
}

/// [R8-NS-M3] Verified bundle paths and bytes read atomically from pinned `O_NOFOLLOW` file
/// descriptors while holding a shared bundle `flock` (`LOCK_SH`).
pub struct LockedGenerationBundle {
    pub summary_path: PathBuf,
    pub enc_path: PathBuf,
    pub key_path: PathBuf,
    pub summary_bytes: Vec<u8>,
    pub enc_bytes: Vec<u8>,
    pub key_bytes: zeroize::Zeroizing<Vec<u8>>,
}

impl fmt::Debug for LockedGenerationBundle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockedGenerationBundle")
            .field("summary_path", &self.summary_path)
            .field("enc_path", &self.enc_path)
            .field("key_path", &self.key_path)
            .field("summary_bytes_len", &self.summary_bytes.len())
            .field("enc_bytes_len", &self.enc_bytes.len())
            .field("key_bytes", &"<redacted>")
            .finish()
    }
}

/// [R8-NS-M3] Atomically resolves and reads a `(summary_path, enc_path, key_path)` bundle under a
/// shared `flock` (`LOCK_SH`) on the bundle lockfile derived by
/// [`generation_manifest_and_lock_paths`], opening all three files (`O_NOFOLLOW`, bounded regular
/// files, private `0o077 == 0` key permissions on Unix), verifying SHA-384 against the manifest,
/// and reading their exact bytes from those SAME open file descriptors BEFORE releasing `LOCK_SH`.
///
/// Falls back cleanly to reading the passed direct paths when no matching generation manifest sits
/// beside `summary_path`.
pub fn read_verified_generation_bundle(
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
) -> Result<LockedGenerationBundle> {
    read_bundle(summary_path, enc_path, key_path, ReadHooks::default())
}

/// [R9-NS-M4] Shared-locked, manifest-aware summary receipt reader for offline verification
/// (`noldor verify`):
/// - Checks for the `.<stem>.gen.json` manifest beside `summary_path` and acquires `LOCK_SH` on
///   `.<stem>.gen.lock` (retrying cleanly on concurrent first-publication races).
/// - Verifies the summary filename matches the manifest and verifies ONLY the immutable generation
///   summary file's SHA-384 against `manifest.summary_sha384` (WITHOUT requiring `audit.key` or
///   `audit.enc`), returning `(resolved_summary_path, summary_bytes)`.
/// - Falls back cleanly to reading `summary_path` directly with `O_NOFOLLOW` and
///   [`MAX_SUMMARY_RECEIPT_FILE_BYTES`] when no manifest exists or the manifest does not match
///   `summary_path`.
pub fn read_verified_summary_receipt(summary_path: &Path) -> Result<(PathBuf, Vec<u8>)> {
    read_summary(summary_path, ReadHooks::default())
}

/// [R7-N-H2] Atomically resolves a `(summary_path, enc_path, key_path)` bundle through the single
/// published `.<stem>.gen.json` generation manifest sitting beside `summary_path`, verifying that:
/// - The manifest is a bounded non-symlink regular file matching this bundle's target paths.
/// - `generation_dir` is a valid, non-symlink private generation directory inside `summary_path`'s
///   parent directory.
/// - All three immutable generation files (`summary.receipt.json`, `audit.enc`, `audit.key`) exist
///   as non-symlink regular files (with private `0o077 == 0` permissions on `audit.key` on Unix)
///   and match the manifest's SHA-384 digests in constant time.
///
/// Falls back to the passed direct paths `(summary_path, enc_path, key_path)` ONLY when no
/// manifest sits beside `summary_path` (e.g., standalone copied files) OR when the caller
/// explicitly passed an alternative `enc_path`/`key_path` outside the manifest's recorded bundle.
/// Fails closed if a matching manifest is corrupt, truncated, symlinked, or fails SHA-384 checks.
pub fn resolve_generation_bundle_paths(
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    resolve_generation_bundle_paths_inner(summary_path, enc_path, key_path)
}

/// Reads a 256-bit hex-encoded audit archive key from `key_path` into a [`Zeroizing`] buffer.
///
/// On Unix, refuses symlinks, non-regular files, and files with group or world permissions
/// (`mode & 0o077 != 0`).
pub fn read_audit_key_file(key_path: &Path) -> Result<Zeroizing<[u8; 32]>> {
    parse_audit_key(&read_private_key_bytes(key_path)?, key_path)
}

impl LockedGenerationBundle {
    /// Decrypt the matching archive and key read under the same lock as the receipt.
    pub fn decrypt_archive(&self) -> Result<LocalAuditArchive> {
        let key = parse_audit_key(&self.key_bytes, &self.key_path)?;
        decrypt_audit_archive(&self.enc_bytes, &key)
    }
}

fn parse_audit_key(raw: &[u8], key_path: &Path) -> Result<Zeroizing<[u8; 32]>> {
    let text = std::str::from_utf8(raw)
        .with_context(|| format!("audit key file {} is not valid UTF-8", key_path.display()))?;
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        bail!(
            "invalid audit key hex length in {}: expected 64 hex chars (32 bytes), got {}",
            key_path.display(),
            trimmed.len()
        );
    }
    let mut key = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(trimmed, &mut key[..])
        .with_context(|| format!("invalid hex in audit key file {}", key_path.display()))?;
    Ok(key)
}

/// A single selectively disclosed turn accompanied by its raw base64 bodies, optional exact UTF-8
/// representation, and SHA-384 Merkle inclusion proof.
///
/// [R6-N-M9] Enforces per-field string length bounds and Merkle proof depth (`<= 32` steps)
/// DURING deserialization before allocating large buffers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevealedTurn {
    pub leaf: TurnLeafRecord,
    pub merkle_proof: MerkleProof,
    #[serde(deserialize_with = "deserialize_bounded_body_b64")]
    pub request_body_b64: String,
    #[serde(deserialize_with = "deserialize_bounded_body_b64")]
    pub response_body_b64: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_bounded_body_utf8"
    )]
    pub request_body_utf8: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_bounded_body_utf8"
    )]
    pub response_body_utf8: Option<String>,
}

/// Bundle produced by [`reveal_turns_from_archive`] (`noldor reveal`) and verified offline by
/// [`verify_revealed_turns`] against a [`SignedSummaryReceipt`].
///
/// [R6-N-M9] Enforces [`MAX_SUMMARY_TURNS`], Merkle proof depth (`<= 32` steps), per-field string
/// length bounds, and cumulative decoded body budget (`<= 128 MiB`) DURING deserialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevealedTurnsBundle {
    #[serde(deserialize_with = "deserialize_bounded_protocol")]
    pub protocol: String,
    #[serde(deserialize_with = "deserialize_bounded_hex_digest")]
    pub summary_merkle_root_sha384: String,
    #[serde(deserialize_with = "deserialize_bounded_revealed_turns")]
    pub revealed_turns: Vec<RevealedTurn>,
}

/// Verifies that a decrypted [`LocalAuditArchive`]'s turn leaves match `summary`'s session
/// metadata and signed SHA-384 Merkle root **without** decompressing any turn request or response
/// bodies.
///
/// Validates protocol/schema versions, `conn_id`, case-insensitive `host`, non-empty turns
/// matching `summary.payload.turns_count`, unique `turn_index` values, and constant-time equality
/// against `summary.payload.transcript_merkle_root_sha384`.
pub fn verify_archive_merkle_root(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
) -> Result<()> {
    verified_archive_index(summary, archive).map(drop)
}

struct ArchiveIndex {
    levels: Vec<Vec<[u8; 48]>>,
    positions: HashMap<u64, usize>,
}

fn verified_archive_index(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
) -> Result<ArchiveIndex> {
    let expected_root = expected_archive_root(summary, archive)?;
    let mut positions = HashMap::with_capacity(archive.turns.len());
    let mut leaves = Vec::with_capacity(archive.turns.len());
    for (pos, entry) in archive.turns.iter().enumerate() {
        if positions.insert(entry.leaf.turn_index, pos).is_some() {
            bail!(
                "duplicate turn_index {} in LocalAuditArchive",
                entry.leaf.turn_index
            );
        }
        leaves.push(compute_turn_leaf_sha384(&entry.leaf));
    }
    let levels = build_merkle_levels(leaves);
    let root = levels.last().expect("validated nonempty archive")[0];
    if !bool::from(root.ct_eq(&expected_root)) {
        bail!(
            "LocalAuditArchive Merkle root {} does not match summary receipt transcript_merkle_root_sha384 {}",
            hex::encode(root),
            summary.payload.transcript_merkle_root_sha384
        );
    }
    Ok(ArchiveIndex { levels, positions })
}

fn expected_archive_root(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
) -> Result<[u8; 48]> {
    if summary.payload.protocol != SUMMARY_RECEIPT_PROTOCOL {
        bail!(
            "unsupported summary receipt protocol {:?} (expected {:?})",
            summary.payload.protocol,
            SUMMARY_RECEIPT_PROTOCOL
        );
    }
    archive.validate_metadata()?;
    if archive.conn_id != summary.payload.conn_id {
        bail!(
            "LocalAuditArchive conn_id {} does not match summary receipt conn_id {}",
            archive.conn_id,
            summary.payload.conn_id
        );
    }
    if !archive.host.eq_ignore_ascii_case(&summary.payload.host) {
        bail!(
            "LocalAuditArchive host {:?} does not match summary receipt host {:?}",
            archive.host,
            summary.payload.host
        );
    }
    if archive.turns.is_empty() {
        bail!("LocalAuditArchive contains no turns");
    }
    if summary.payload.turns_count > MAX_SUMMARY_TURNS {
        bail!(
            "summary receipt turns_count {} exceeds maximum allowed ({MAX_SUMMARY_TURNS})",
            summary.payload.turns_count
        );
    }
    if archive.turns.len() != summary.payload.turns_count {
        bail!(
            "LocalAuditArchive turn count {} does not match summary receipt turns_count {}",
            archive.turns.len(),
            summary.payload.turns_count
        );
    }

    decode_sha384_hex(&summary.payload.transcript_merkle_root_sha384)
        .context("invalid transcript_merkle_root_sha384 in summary receipt")
}

impl LocalAuditTurnEntry {
    fn request_body(&self, pos: usize, total: &mut usize) -> Result<Zeroizing<Vec<u8>>> {
        decode_archive_body(
            "request",
            &self.request_body_zstd_b64,
            &self.leaf.request_body_sha384,
            pos,
            self.leaf.turn_index,
            total,
        )
    }
    fn response_body(&self, pos: usize, total: &mut usize) -> Result<Zeroizing<Vec<u8>>> {
        decode_archive_body(
            "response",
            &self.response_body_zstd_b64,
            &self.leaf.response_body_sha384,
            pos,
            self.leaf.turn_index,
            total,
        )
    }
}

fn decode_archive_body(
    label: &str,
    encoded: &str,
    expected_sha: &str,
    pos: usize,
    turn_index: u64,
    total_body_bytes: &mut usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let zstd_len = base64_decoded_len_no_alloc(encoded).with_context(|| {
        format!(
            "validate base64 length of {label}_body_zstd_b64 for turn_index {}",
            turn_index
        )
    })?;
    if zstd_len > MAX_TURN_BODY_ZSTD_BYTES {
        bail!(
            "audit archive compressed {label} body ({zstd_len} bytes) for turn_index {} exceeds maximum allowed ({MAX_TURN_BODY_ZSTD_BYTES} bytes)",
            turn_index
        );
    }
    let zstd = Zeroizing::new(base64_decode(encoded).with_context(|| {
        format!(
            "base64 decode {label}_body_zstd_b64 for turn_index {}",
            turn_index
        )
    })?);
    let remaining = MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES.saturating_sub(*total_body_bytes);
    let cap = MAX_TURN_BODY_DECOMPRESSED_BYTES.min(remaining);
    if let Some(declared) = zstd_declared_frame_content_size(zstd.as_slice())
        && declared > cap as u64
    {
        bail!(
            "audit archive {label} body zstd frame header for turn_index {} declares {declared} bytes, exceeding remaining budget ({cap} bytes)",
            turn_index
        );
    }
    let bytes = Zeroizing::new(zstd_decode_bounded(zstd.as_slice(), cap).with_context(|| {
        format!(
            "bounded zstd decode {label} body for turn_index {}",
            turn_index
        )
    })?);
    drop(zstd);
    *total_body_bytes = total_body_bytes.saturating_add(bytes.len());
    if *total_body_bytes > MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES {
        bail!(
            "cumulative revealed turn body bytes ({total_body_bytes}) exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} bytes)"
        );
    }
    let actual_sha = hex::encode(sha384_bytes(bytes.as_slice()));
    if actual_sha != expected_sha {
        bail!(
            "audit archive {label}_body SHA-384 mismatch at leaf_index {} (turn_index {}): computed {} != leaf {}",
            pos,
            turn_index,
            actual_sha,
            expected_sha
        );
    }
    Ok(bytes)
}

fn reveal_body(bytes: Zeroizing<Vec<u8>>) -> (String, Option<String>) {
    let utf8 = std::str::from_utf8(&bytes).ok().map(str::to_owned);
    (base64_encode(&bytes), utf8)
}

/// Selectively reveals turns from a decrypted [`LocalAuditArchive`] with Merkle inclusion proofs
/// anchored to `summary.payload.transcript_merkle_root_sha384`.
///
/// - If `turn_indices` is empty, reveals ALL turns in archive order.
/// - Otherwise reveals the turns whose `leaf.turn_index` matches each requested index (deduplicating
///   duplicate requests while failing if any requested `turn_index` is absent).
pub fn reveal_turns_from_archive(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
    turn_indices: &[u64],
) -> Result<RevealedTurnsBundle> {
    reveal_turns_with_json(summary, archive, turn_indices).map(|(bundle, _)| bundle)
}

/// Returns the reveal and its exact size-limited export, including any mirror omissions.
pub fn reveal_turns_with_json(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
    turn_indices: &[u64],
) -> Result<(RevealedTurnsBundle, Zeroizing<Vec<u8>>)> {
    let index = verified_archive_index(summary, archive)?;
    let selected_positions: Vec<usize> = if turn_indices.is_empty() {
        (0..archive.turns.len()).collect()
    } else {
        let mut selected = vec![false; archive.turns.len()];
        let mut positions = Vec::with_capacity(turn_indices.len().min(archive.turns.len()));
        for &req_turn_idx in turn_indices {
            let Some(&pos) = index.positions.get(&req_turn_idx) else {
                let available: Vec<_> = archive
                    .turns
                    .iter()
                    .map(|turn| turn.leaf.turn_index)
                    .collect();
                bail!(
                    "requested turn_index {req_turn_idx} not found in LocalAuditArchive (available turn indices: {available:?})"
                );
            };
            if !selected[pos] {
                selected[pos] = true;
                positions.push(pos);
            }
        }
        positions
    };

    let mut total_body_bytes: usize = 0;
    let mut revealed_turns = Vec::with_capacity(selected_positions.len());
    for pos in selected_positions {
        let entry = &archive.turns[pos];

        let (request_body_b64, request_body_utf8) =
            reveal_body(entry.request_body(pos, &mut total_body_bytes)?);
        let (response_body_b64, response_body_utf8) =
            reveal_body(entry.response_body(pos, &mut total_body_bytes)?);

        revealed_turns.push(RevealedTurn {
            leaf: entry.leaf.clone(),
            merkle_proof: merkle_proof_from_levels(&index.levels, pos)?,
            request_body_b64,
            response_body_b64,
            request_body_utf8,
            response_body_utf8,
        });
    }

    let mut bundle = RevealedTurnsBundle {
        protocol: REVEAL_BUNDLE_PROTOCOL.to_string(),
        summary_merkle_root_sha384: summary.payload.transcript_merkle_root_sha384.clone(),
        revealed_turns,
    };
    let bytes =
        enforce_revealed_bundle_size_limit(&mut bundle, MAX_REVEALED_BUNDLE_SERIALIZED_BYTES)?;
    Ok((bundle, bytes))
}

fn enforce_revealed_bundle_size_limit(
    bundle: &mut RevealedTurnsBundle,
    max_serialized_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut writer = CappedVecWriter::new(max_serialized_bytes);
    if let Err(error) = serde_json::to_writer_pretty(&mut writer, bundle) {
        if !writer.exceeded {
            return Err(error).context("serialize revealed turns bundle");
        }
        let mut changed = false;
        for turn in &mut bundle.revealed_turns {
            changed |= turn.request_body_utf8.take().is_some();
            changed |= turn.response_body_utf8.take().is_some();
        }
        if !changed {
            return Err(error.into());
        }
        writer.buf.zeroize();
        writer.exceeded = false;
        serde_json::to_writer_pretty(&mut writer, bundle)
            .context("serialize revealed turns bundle without optional UTF-8 mirrors")?;
    }
    Ok(writer.into_inner())
}

/// Binds a verified signature to the exact borrowed summary used for all reveal checks.
pub struct VerifiedRevealSummary<'a> {
    summary: &'a SignedSummaryReceipt,
    verified: VerifiedSummaryReceipt,
}

/// Verify once, before opening potentially large reveal or archive bodies.
pub fn verify_summary_for_reveal<'a>(
    summary: &'a SignedSummaryReceipt,
    expected_vk: Option<&PqDualVerifyingKey>,
) -> Result<VerifiedRevealSummary<'a>> {
    Ok(VerifiedRevealSummary {
        summary,
        verified: summary.verify(expected_vk)?,
    })
}

impl VerifiedRevealSummary<'_> {
    pub fn verified(&self) -> &VerifiedSummaryReceipt {
        &self.verified
    }

    pub fn payload(&self) -> &NoldorSummaryReceipt {
        &self.summary.payload
    }

    /// Verify every request and response without constructing a plaintext export.
    pub fn verify_archive(&self, archive: &LocalAuditArchive) -> Result<usize> {
        self.verify_archive_with_outputs(archive, |_| Ok(()))
    }

    /// Check output bodies in order, skipping only authenticated checkpoints.
    /// The result is the physical leaf count, including every intermediate segment.
    pub fn verify_archive_with_outputs(
        &self,
        archive: &LocalAuditArchive,
        mut check: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<usize> {
        verify_archive_merkle_root(self.summary, archive)?;
        let mut total = 0;
        let mut gemini = crate::gemini::Decode::default();
        for (pos, turn) in archive.turns.iter().enumerate() {
            verify_tool_digest(self.summary, &turn.leaf, pos)?;
            let request = turn.request_body(pos, &mut total)?;
            let response = turn.response_body(pos, &mut total)?;
            verify_turn_contents(
                self.summary,
                &turn.leaf,
                pos,
                request,
                &response,
                &mut total,
                Some(&mut gemini),
            )?;
            if !gemini.pending() {
                check(&response)?;
            }
        }
        if gemini.pending() || gemini.count() != self.payload().gemini_continuations {
            bail!("Gemini continuation evidence does not match the archive");
        }
        Ok(archive.turns.len())
    }

    pub fn verify_turns(&self, bundle: &RevealedTurnsBundle) -> Result<usize> {
        verify_turns_against_summary(self.summary, bundle, &self.verified)
    }
}

/// Cryptographically verifies a [`RevealedTurnsBundle`] against a [`SignedSummaryReceipt`].
///
/// Checks:
/// 1. Full [`SignedSummaryReceipt::verify`] (including Dual-PQ signatures & optional pinned `expected_vk`).
/// 2. `bundle.protocol == "noldor-reveal-v1"`.
/// 3. `bundle.summary_merkle_root_sha384 == summary.payload.transcript_merkle_root_sha384`.
/// 4. Non-empty `revealed_turns` with unique `leaf_index` and `total_leaves == summary.payload.turns_count`.
/// 5. For EVERY revealed turn:
///    - `SHA-384(decoded request_body_b64) == leaf.request_body_sha384` (and exact byte match with
///      `request_body_utf8` if `Some`),
///    - `SHA-384(decoded response_body_b64) == leaf.response_body_sha384` (and exact byte match with
///      `response_body_utf8` if `Some`),
///    - [`verify_merkle_proof`] succeeds against `verified.merkle_root_sha384`.
///
/// Returns the number of verified revealed turns.
pub fn verify_revealed_turns(
    summary: &SignedSummaryReceipt,
    bundle: &RevealedTurnsBundle,
    expected_vk: Option<&PqDualVerifyingKey>,
) -> Result<usize> {
    verify_summary_for_reveal(summary, expected_vk)?.verify_turns(bundle)
}

fn verify_revealed_body(
    label: &str,
    encoded: &str,
    mirror: Option<&str>,
    expected_sha: &str,
    idx: usize,
    leaf_index: usize,
    total_decoded_body_bytes: &mut usize,
) -> Result<Vec<u8>> {
    let expected_len = base64_decoded_len_no_alloc(encoded).with_context(|| {
        format!(
            "validate base64 length of {label}_body_b64 for revealed turn #{idx} (leaf_index {})",
            leaf_index
        )
    })?;
    if expected_len > MAX_TURN_BODY_DECOMPRESSED_BYTES {
        bail!(
            "revealed turn #{idx} (leaf_index {}) {label}_body decoded size ({expected_len} bytes) exceeds maximum allowed ({MAX_TURN_BODY_DECOMPRESSED_BYTES} bytes)",
            leaf_index
        );
    }
    let remaining = MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES.saturating_sub(*total_decoded_body_bytes);
    if expected_len > remaining {
        bail!(
            "revealed turn #{idx} (leaf_index {}) {label}_body decoded size ({expected_len} bytes) exceeds remaining cumulative bundle budget ({remaining} bytes)",
            leaf_index
        );
    }
    if let Some(utf8) = mirror
        && utf8.len() != expected_len
    {
        bail!(
            "revealed turn #{idx} (leaf_index {}) {label}_body_utf8 does not match decoded {label}_body_b64",
            leaf_index
        );
    }

    let bytes = base64_decode(encoded).with_context(|| {
        format!(
            "base64 decode {label}_body_b64 for revealed turn #{idx} (leaf_index {})",
            leaf_index
        )
    })?;
    *total_decoded_body_bytes = total_decoded_body_bytes.saturating_add(bytes.len());
    if *total_decoded_body_bytes > MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES {
        bail!(
            "cumulative revealed turn body bytes ({total_decoded_body_bytes}) exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} bytes)"
        );
    }
    let actual_sha = hex::encode(sha384_bytes(&bytes));
    if actual_sha != expected_sha {
        bail!(
            "revealed turn #{idx} (leaf_index {}) {label}_body SHA-384 mismatch: computed {} != leaf {}",
            leaf_index,
            actual_sha,
            expected_sha
        );
    }
    if let Some(utf8) = mirror
        && utf8.as_bytes() != bytes.as_slice()
    {
        bail!(
            "revealed turn #{idx} (leaf_index {}) {label}_body_utf8 does not match decoded {label}_body_b64",
            leaf_index
        );
    }
    Ok(bytes)
}

fn verify_tool_digest(
    summary: &SignedSummaryReceipt,
    leaf: &TurnLeafRecord,
    position: usize,
) -> Result<()> {
    let require_empty_tools = summary.payload.assurance_tier == AssuranceTier::PureInference
        || summary.payload.tools_seen == Some(false)
        || summary.payload.tool_calls_seen == Some(false);
    if !require_empty_tools {
        return Ok(());
    }
    let empty_tools_digest = empty_tool_calls_digest_sha384_hex();
    if leaf.tool_calls_digest_sha384 != empty_tools_digest {
        bail!(
            "turn #{position} (turn_index {}) has non-empty tool_calls_digest_sha384 {:?}, \
             contradicting summary receipt (assurance_tier={}, tools_seen={:?}; expected empty digest {empty_tools_digest:?})",
            leaf.turn_index,
            leaf.tool_calls_digest_sha384,
            summary.payload.assurance_tier,
            summary.payload.tools_seen,
        );
    }
    Ok(())
}

// Apply exactly the same signed tool, audio and ordered-input claims to both
// the private archive and a selective disclosure.
fn verify_turn_contents(
    summary: &SignedSummaryReceipt,
    leaf: &TurnLeafRecord,
    position: usize,
    request_bytes: Zeroizing<Vec<u8>>,
    response: &[u8],
    total: &mut usize,
    gemini: Option<&mut crate::gemini::Decode>,
) -> Result<()> {
    let p = &summary.payload;
    if p.tool_calls_seen != Some(false) && p.audio_request.is_none() && p.prompt_inputs.is_none()
        && p.gemini_continuations.is_none()
    {
        return Ok(());
    }
    // Leaves commit the wire bodies but carry no encoding or framing headers.
    let mut decoded = request_bytes;
    for _ in 0..crate::http::MAX_CONTENT_ENCODING_LAYERS {
        let remaining = MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES - *total;
        let limit = remaining.min(MAX_TURN_BODY_DECOMPRESSED_BYTES);
        decoded = Zeroizing::new(if crate::sandbox::is_zstd_frame_magic(&decoded) {
            zstd_decode_bounded(&decoded, limit)?
        } else if decoded.starts_with(&[0x1f, 0x8b]) {
            crate::sandbox::gunzip_bounded(&decoded, limit)?
        } else {
            break;
        });
        *total += decoded.len();
    }
    // JSON parser diagnostics may include a private field name.
    let request = crate::policy::parse_json_value_no_duplicate_keys(&decoded)
        .map_err(|_| anyhow!("invalid request JSON for turn #{position}"))?;
    // A selective Merkle proof need not include adjacent leaves. Replay
    // the entire sequence only when checking the complete private archive.
    if p.gemini_continuations.is_some() && let Some(decode) = gemini {
        decode.replay(&p.host, &leaf.request_line, &request, response)
            .map_err(|_| anyhow!("invalid Gemini segment at turn #{position}"))?;
    }
    let answer_digest = || {
        let text = Zeroizing::new(crate::protocol::extract_assistant_text_from_response(
            response,
        ));
        hex::encode(sha384_bytes(text.as_bytes()))
    };
    if let Some(inputs) = &p.prompt_inputs {
        if !crate::audio_request::prompt_reveal(
            &leaf.request_line,
            &request,
            inputs,
            &p.initial_prompt_sha384,
        ) || answer_digest() != p.final_output_sha384
        {
            bail!("turn #{position} does not match the signed prompt");
        }
    } else if let Some(expected) = &p.audio_request
        && expected.handoff.is_some()
    {
        if !expected.matches_handoff_turn(
            position,
            &leaf.request_line,
            &request,
            &p.initial_prompt_sha384,
            &answer_digest(),
            &p.final_output_sha384,
        ) {
            bail!("turn #{position} does not match the signed audio handoff");
        }
    } else if let Some(expected) = &p.audio_request {
        if !expected.matches_isolated_turn(
            p.task_id.as_deref(),
            &p.host,
            &leaf.request_line,
            &request,
            &p.initial_prompt_sha384,
        ) {
            bail!("turn #{position} does not match the signed audio request");
        }
    }
    if p.tool_calls_seen == Some(false)
        && crate::protocol::observed_tool_activity_for_stream(
            crate::protocol::ToolTransport::for_request(&p.host, &leaf.request_line),
            Some(&request),
            response,
            crate::policy::ResponseBodyFraming::Auto,
            p.all_turns_completed_2xx,
        ) != Some(false)
    {
        bail!("turn #{position} does not substantiate tool_calls_seen=false");
    }
    Ok(())
}

fn verify_turns_against_summary(
    summary: &SignedSummaryReceipt,
    bundle: &RevealedTurnsBundle,
    verified: &VerifiedSummaryReceipt,
) -> Result<usize> {
    if bundle.protocol != REVEAL_BUNDLE_PROTOCOL {
        bail!(
            "unsupported reveal bundle protocol {:?} (expected {:?})",
            bundle.protocol,
            REVEAL_BUNDLE_PROTOCOL
        );
    }

    if bundle.summary_merkle_root_sha384 != summary.payload.transcript_merkle_root_sha384 {
        bail!(
            "reveal bundle summary_merkle_root_sha384 {} does not match summary receipt {}",
            bundle.summary_merkle_root_sha384,
            summary.payload.transcript_merkle_root_sha384
        );
    }

    if bundle.revealed_turns.is_empty() {
        bail!("reveal bundle contains no revealed turns");
    }
    if bundle.revealed_turns.len() > MAX_SUMMARY_TURNS {
        bail!(
            "reveal bundle contains {} turns, exceeding maximum allowed ({MAX_SUMMARY_TURNS})",
            bundle.revealed_turns.len()
        );
    }
    if bundle.revealed_turns.len() > summary.payload.turns_count {
        bail!(
            "reveal bundle contains {} turns, exceeding summary receipt turns_count {}",
            bundle.revealed_turns.len(),
            summary.payload.turns_count
        );
    }

    let mut total_decoded_body_bytes: usize = 0;
    let mut seen_leaf_indices = HashSet::with_capacity(bundle.revealed_turns.len());
    for (idx, turn) in bundle.revealed_turns.iter().enumerate() {
        if turn.merkle_proof.total_leaves != summary.payload.turns_count {
            bail!(
                "revealed turn #{idx} proof total_leaves {} does not match summary turns_count {}",
                turn.merkle_proof.total_leaves,
                summary.payload.turns_count
            );
        }
        if turn.merkle_proof.steps.len() > MAX_MERKLE_PROOF_STEPS {
            bail!(
                "revealed turn #{idx} proof depth {} exceeds maximum allowed ({MAX_MERKLE_PROOF_STEPS})",
                turn.merkle_proof.steps.len()
            );
        }
        if !seen_leaf_indices.insert(turn.merkle_proof.leaf_index) {
            bail!(
                "duplicate leaf_index {} in RevealedTurnsBundle",
                turn.merkle_proof.leaf_index
            );
        }

        // Verify Merkle inclusion proof BEFORE allocating/decoding multi-MiB bodies so forged
        // turns fail immediately with zero body allocation.
        let leaf_hash = compute_turn_leaf_sha384(&turn.leaf);
        if !verify_merkle_proof(&leaf_hash, &turn.merkle_proof, &verified.merkle_root_sha384) {
            bail!(
                "Merkle inclusion proof verification failed for revealed turn #{idx} (leaf_index {}, turn_index {})",
                turn.merkle_proof.leaf_index,
                turn.leaf.turn_index
            );
        }

        verify_tool_digest(summary, &turn.leaf, turn.merkle_proof.leaf_index)?;
        // [R6-N-M9] Validate base64 decoded size against both per-body (64 MiB) and remaining
        // cumulative bundle (128 MiB) budgets BEFORE allocating/decoding each body.
        let req_bytes = verify_revealed_body(
            "request",
            &turn.request_body_b64,
            turn.request_body_utf8.as_deref(),
            &turn.leaf.request_body_sha384,
            idx,
            turn.merkle_proof.leaf_index,
            &mut total_decoded_body_bytes,
        )?;
        let resp_bytes = verify_revealed_body(
            "response",
            &turn.response_body_b64,
            turn.response_body_utf8.as_deref(),
            &turn.leaf.response_body_sha384,
            idx,
            turn.merkle_proof.leaf_index,
            &mut total_decoded_body_bytes,
        )?;
        verify_turn_contents(
            summary,
            &turn.leaf,
            turn.merkle_proof.leaf_index,
            Zeroizing::new(req_bytes),
            &resp_bytes,
            &mut total_decoded_body_bytes,
            None,
        )?;
    }

    Ok(bundle.revealed_turns.len())
}

// ============================================================================
// 6. Internal Helpers (Bounded Deserializers, Zstd/Base64 Pre-Checks & Atomic I/O)
// ============================================================================

/// [R8-NS-L13] Unified strict `task_id` validator shared across live protocol flows and offline
/// [`SignedSummaryReceipt::verify`]: non-empty, `<= 128` bytes, printable non-whitespace ASCII
/// only (`0x21..=0x7E`, rejecting all whitespace, control characters, and non-ASCII bytes).
pub fn validate_task_id(task_id: &str) -> Result<()> {
    if task_id.is_empty() || task_id.len() > MAX_TASK_ID_BYTES {
        bail!(
            "invalid task_id length {} (must be 1..={MAX_TASK_ID_BYTES} bytes)",
            task_id.len()
        );
    }
    if !task_id.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        bail!("invalid task_id: all bytes must be printable non-whitespace ASCII 0x21..=0x7E");
    }
    Ok(())
}

/// [R7-N-L2 + R8-NS-L13] Strictly validates a present `task_id` on a [`NoldorSummaryReceipt`]
/// using the unified [`validate_task_id`] validator.
fn validate_summary_task_id(tid: &str) -> Result<()> {
    validate_task_id(tid).with_context(|| format!("summary receipt has invalid task_id {tid:?}"))
}

/// [R7-N-M7] Parses a serialized [`RevealedTurnsBundle`] JSON slice with strict raw-byte,
/// per-field, base64 non-whitespace, container depth, turn count, and cumulative encoded-string
/// pre-validation BEFORE `serde_json` allocates scratch buffers or materializes turn strings.
pub fn parse_revealed_turns_bundle_bounded(bytes: &[u8]) -> Result<RevealedTurnsBundle> {
    if bytes.len() > MAX_REVEALED_BUNDLE_SERIALIZED_BYTES {
        bail!(
            "RevealedTurnsBundle serialized size ({} bytes) exceeds maximum allowed ({MAX_REVEALED_BUNDLE_SERIALIZED_BYTES} bytes)",
            bytes.len()
        );
    }
    prevalidate_revealed_bundle_json_raw(bytes)?;
    serde_json::from_slice(bytes).context("parse RevealedTurnsBundle JSON")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawBundleObjectKind {
    Root,
    Turn,
    Leaf,
    MerkleProof,
    ProofStep,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawBundleFieldKind {
    Protocol,
    HexDigest,
    RequestLine,
    CanonicalModel,
    ReasoningEffort,
    BodyB64,
    BodyUtf8,
    RevealedTurns,
    Leaf,
    MerkleProof,
    Steps,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawBundleArrayKind {
    RevealedTurns,
    Steps,
    Other,
}

enum RawBundleContainer {
    Object {
        kind: RawBundleObjectKind,
        expect_key: bool,
        expect_colon: bool,
        expect_value: bool,
        current_key: Option<RawBundleFieldKind>,
    },
    Array {
        kind: RawBundleArrayKind,
        expect_elem_or_close: bool,
        count: usize,
    },
}

fn classify_raw_bundle_key_for_object(
    obj_kind: RawBundleObjectKind,
    key: &[u8],
) -> RawBundleFieldKind {
    match (obj_kind, key) {
        (RawBundleObjectKind::Root, b"protocol") => RawBundleFieldKind::Protocol,
        (RawBundleObjectKind::Root, b"summary_merkle_root_sha384") => RawBundleFieldKind::HexDigest,
        (RawBundleObjectKind::Root, b"revealed_turns") => RawBundleFieldKind::RevealedTurns,
        (RawBundleObjectKind::Turn, b"leaf") => RawBundleFieldKind::Leaf,
        (RawBundleObjectKind::Turn, b"merkle_proof") => RawBundleFieldKind::MerkleProof,
        (RawBundleObjectKind::Turn, b"request_body_b64" | b"response_body_b64") => {
            RawBundleFieldKind::BodyB64
        }
        (RawBundleObjectKind::Turn, b"request_body_utf8" | b"response_body_utf8") => {
            RawBundleFieldKind::BodyUtf8
        }
        (RawBundleObjectKind::Leaf, b"request_line") => RawBundleFieldKind::RequestLine,
        (
            RawBundleObjectKind::Leaf,
            b"request_body_sha384" | b"response_body_sha384" | b"tool_calls_digest_sha384",
        ) => RawBundleFieldKind::HexDigest,
        (RawBundleObjectKind::Leaf, b"canonical_model") => RawBundleFieldKind::CanonicalModel,
        (RawBundleObjectKind::Leaf, b"reasoning_effort") => RawBundleFieldKind::ReasoningEffort,
        (RawBundleObjectKind::MerkleProof, b"steps") => RawBundleFieldKind::Steps,
        (RawBundleObjectKind::ProofStep, b"sibling_sha384_hex") => RawBundleFieldKind::HexDigest,
        _ => RawBundleFieldKind::Unknown,
    }
}

#[inline]
fn parse_hex4_u16(slice: &[u8]) -> Option<u16> {
    if slice.len() != 4 {
        return None;
    }
    let mut val = 0u16;
    for &b in slice {
        let nib = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | nib;
    }
    Some(val)
}

#[inline]
fn is_json_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Zero-allocation raw JSON token pre-scanner for [`RevealedTurnsBundle`]. Enforces schema object
/// form (`[R8-NS-M8]` — rejecting positional-array struct deserialization at the root
/// `RevealedTurnsBundle`, each `revealed_turns` element, each `leaf`, each `merkle_proof`, and
/// each `steps` element), nesting depth, array element bounds, per-field raw/unescaped string
/// lengths, strict base64 non-whitespace, and cumulative encoded-string budget BEFORE `serde_json`
/// allocates scratch memory for any string.
fn prevalidate_revealed_bundle_json_raw(bytes: &[u8]) -> Result<()> {
    const MAX_JSON_DEPTH: usize = 32;
    const MAX_KEY_RAW_LEN: usize = MAX_LEAF_REQUEST_LINE_BYTES;

    let mut pos = 0usize;
    let mut stack: Vec<RawBundleContainer> = Vec::with_capacity(8);
    let mut seen_root = false;
    let mut cumulative_encoded_bytes: usize = 0;

    while pos < bytes.len() {
        while pos < bytes.len() && is_json_ascii_ws(bytes[pos]) {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let b = bytes[pos];

        // [R8-NS-M8] Require JSON object form `{...}` at the root `RevealedTurnsBundle`!
        if stack.is_empty() {
            if seen_root {
                bail!("unexpected trailing token after RevealedTurnsBundle root JSON object");
            }
            if b != b'{' {
                bail!("RevealedTurnsBundle JSON root must be an object ({{...}})");
            }
            seen_root = true;
            stack.push(RawBundleContainer::Object {
                kind: RawBundleObjectKind::Root,
                expect_key: true,
                expect_colon: false,
                expect_value: false,
                current_key: None,
            });
            pos += 1;
            continue;
        }

        let mut required_child_obj: Option<RawBundleObjectKind> = None;
        let mut required_child_arr: Option<RawBundleArrayKind> = None;
        let mut is_object_key = false;
        let mut value_field_kind: Option<RawBundleFieldKind> = None;

        match stack.last_mut().expect("stack is non-empty") {
            RawBundleContainer::Object {
                expect_key,
                expect_colon,
                expect_value,
                current_key,
                ..
            } => {
                if *expect_colon {
                    if b != b':' {
                        bail!("expected ':' after object key in RevealedTurnsBundle JSON");
                    }
                    *expect_colon = false;
                    *expect_value = true;
                    pos += 1;
                    continue;
                }
                if *expect_key {
                    if b == b'}' {
                        stack.pop();
                        pos += 1;
                        continue;
                    }
                    if b != b'"' {
                        bail!("expected string object key or '}}' in RevealedTurnsBundle JSON");
                    }
                    is_object_key = true;
                } else if *expect_value {
                    if matches!(b, b'}' | b']' | b',' | b':') {
                        bail!("expected JSON value after ':' in RevealedTurnsBundle JSON");
                    }
                    match *current_key {
                        Some(RawBundleFieldKind::Leaf) => {
                            if b != b'{' {
                                bail!(
                                    "TurnLeafRecord field 'leaf' must be a JSON object ({{...}})"
                                );
                            }
                            required_child_obj = Some(RawBundleObjectKind::Leaf);
                        }
                        Some(RawBundleFieldKind::MerkleProof) => {
                            if b != b'{' {
                                bail!(
                                    "MerkleProof field 'merkle_proof' must be a JSON object ({{...}})"
                                );
                            }
                            required_child_obj = Some(RawBundleObjectKind::MerkleProof);
                        }
                        Some(RawBundleFieldKind::RevealedTurns) => {
                            if b != b'[' {
                                bail!(
                                    "RevealedTurnsBundle field 'revealed_turns' must be a JSON array ([...])"
                                );
                            }
                            required_child_arr = Some(RawBundleArrayKind::RevealedTurns);
                        }
                        Some(RawBundleFieldKind::Steps) => {
                            if b != b'[' {
                                bail!(
                                    "MerkleProof field 'steps' must be a JSON array ([...])"
                                );
                            }
                            required_child_arr = Some(RawBundleArrayKind::Steps);
                        }
                        other => {
                            value_field_kind = Some(other.unwrap_or(RawBundleFieldKind::Unknown));
                        }
                    }
                    *expect_value = false;
                } else {
                    match b {
                        b',' => {
                            *expect_key = true;
                            *current_key = None;
                            pos += 1;
                            continue;
                        }
                        b'}' => {
                            stack.pop();
                            pos += 1;
                            continue;
                        }
                        _ => {
                            bail!(
                                "expected ',' or '}}' after object value in RevealedTurnsBundle JSON"
                            );
                        }
                    }
                }
            }
            RawBundleContainer::Array {
                kind,
                expect_elem_or_close,
                count,
            } => {
                if *expect_elem_or_close {
                    if b == b']' {
                        stack.pop();
                        pos += 1;
                        continue;
                    }
                    if matches!(b, b',' | b':' | b'}') {
                        bail!("expected JSON array element or ']' in RevealedTurnsBundle JSON");
                    }
                    *count += 1;
                    match *kind {
                        RawBundleArrayKind::RevealedTurns => {
                            if *count > MAX_SUMMARY_TURNS {
                                bail!(
                                    "RevealedTurnsBundle revealed_turns exceeds maximum allowed ({MAX_SUMMARY_TURNS})"
                                );
                            }
                            if b != b'{' {
                                bail!(
                                    "each element of RevealedTurnsBundle revealed_turns must be a JSON object ({{...}})"
                                );
                            }
                            required_child_obj = Some(RawBundleObjectKind::Turn);
                        }
                        RawBundleArrayKind::Steps => {
                            if *count > MAX_MERKLE_PROOF_STEPS {
                                bail!(
                                    "MerkleProof steps length exceeds maximum allowed ({MAX_MERKLE_PROOF_STEPS})"
                                );
                            }
                            if b != b'{' {
                                bail!(
                                    "each element of MerkleProof steps must be a JSON object ({{...}})"
                                );
                            }
                            required_child_obj = Some(RawBundleObjectKind::ProofStep);
                        }
                        RawBundleArrayKind::Other => {
                            value_field_kind = Some(RawBundleFieldKind::Unknown);
                        }
                    }
                    *expect_elem_or_close = false;
                } else {
                    match b {
                        b',' => {
                            *expect_elem_or_close = true;
                            pos += 1;
                            continue;
                        }
                        b']' => {
                            stack.pop();
                            pos += 1;
                            continue;
                        }
                        _ => {
                            bail!(
                                "expected ',' or ']' after array element in RevealedTurnsBundle JSON"
                            );
                        }
                    }
                }
            }
        }

        match b {
            b'{' => {
                if stack.len() >= MAX_JSON_DEPTH {
                    bail!(
                        "RevealedTurnsBundle JSON nesting depth exceeds maximum allowed ({MAX_JSON_DEPTH})"
                    );
                }
                stack.push(RawBundleContainer::Object {
                    kind: required_child_obj.unwrap_or(RawBundleObjectKind::Other),
                    expect_key: true,
                    expect_colon: false,
                    expect_value: false,
                    current_key: None,
                });
                pos += 1;
            }
            b'[' => {
                if stack.len() >= MAX_JSON_DEPTH {
                    bail!(
                        "RevealedTurnsBundle JSON nesting depth exceeds maximum allowed ({MAX_JSON_DEPTH})"
                    );
                }
                stack.push(RawBundleContainer::Array {
                    kind: required_child_arr.unwrap_or(RawBundleArrayKind::Other),
                    expect_elem_or_close: true,
                    count: 0,
                });
                pos += 1;
            }
            b'"' => {
                let field_kind = if is_object_key {
                    None
                } else {
                    Some(value_field_kind.unwrap_or(RawBundleFieldKind::Unknown))
                };

                let (max_unescaped, max_raw, reject_ws, count_encoded, label) = match field_kind {
                    None => (MAX_KEY_RAW_LEN, MAX_KEY_RAW_LEN, false, false, "object_key"),
                    Some(RawBundleFieldKind::Protocol) => (
                        MAX_PROTOCOL_FIELD_LEN,
                        MAX_PROTOCOL_FIELD_LEN * 6,
                        false,
                        false,
                        "protocol",
                    ),
                    Some(RawBundleFieldKind::HexDigest) => (
                        MAX_HEX_DIGEST_FIELD_LEN,
                        MAX_HEX_DIGEST_FIELD_LEN * 6,
                        false,
                        true,
                        "sha384_hex",
                    ),
                    Some(RawBundleFieldKind::RequestLine) => (
                        MAX_LEAF_REQUEST_LINE_BYTES,
                        MAX_LEAF_REQUEST_LINE_BYTES * 6,
                        false,
                        true,
                        "request_line",
                    ),
                    Some(RawBundleFieldKind::CanonicalModel) => (
                        MAX_CANONICAL_MODEL_FIELD_LEN,
                        MAX_CANONICAL_MODEL_FIELD_LEN * 6,
                        false,
                        true,
                        "canonical_model",
                    ),
                    Some(RawBundleFieldKind::ReasoningEffort) => (
                        MAX_REASONING_EFFORT_FIELD_LEN,
                        MAX_REASONING_EFFORT_FIELD_LEN * 6,
                        false,
                        true,
                        "reasoning_effort",
                    ),
                    Some(RawBundleFieldKind::BodyB64) => (
                        MAX_TURN_BODY_B64_BYTES,
                        MAX_TURN_BODY_B64_BYTES
                            .saturating_mul(2)
                            .min(MAX_REVEALED_BUNDLE_SERIALIZED_BYTES),
                        true,
                        true,
                        "turn_body_b64",
                    ),
                    Some(RawBundleFieldKind::BodyUtf8) => (
                        MAX_TURN_BODY_DECOMPRESSED_BYTES,
                        MAX_REVEALED_BUNDLE_SERIALIZED_BYTES,
                        false,
                        true,
                        "turn_body_utf8",
                    ),
                    Some(
                        RawBundleFieldKind::RevealedTurns
                        | RawBundleFieldKind::Leaf
                        | RawBundleFieldKind::MerkleProof
                        | RawBundleFieldKind::Steps
                        | RawBundleFieldKind::Unknown,
                    ) => (
                        MAX_TURN_BODY_B64_BYTES,
                        MAX_REVEALED_BUNDLE_SERIALIZED_BYTES,
                        false,
                        true,
                        "string_field",
                    ),
                };

                pos += 1; // skip opening '"'
                let content_start = pos;
                let mut unescaped_len: usize = 0;
                let mut key_buf = [0u8; 64];
                let mut key_buf_len: usize = 0;
                let mut key_overflow = false;
                let mut closed = false;

                while pos < bytes.len() {
                    let ch = bytes[pos];
                    if ch == b'"' {
                        pos += 1;
                        closed = true;
                        break;
                    }
                    let delta = if ch == b'\\' {
                        pos += 1;
                        if pos >= bytes.len() {
                            bail!("unterminated escape sequence in RevealedTurnsBundle JSON string");
                        }
                        let esc = bytes[pos];
                        match esc {
                            b'"' | b'\\' | b'/' | b'b' | b'f' => {
                                if is_object_key && !key_overflow {
                                    if key_buf_len < key_buf.len() {
                                        key_buf[key_buf_len] = match esc {
                                            b'"' => b'"',
                                            b'\\' => b'\\',
                                            b'/' => b'/',
                                            b'b' => 0x08,
                                            b'f' => 0x0c,
                                            _ => unreachable!(),
                                        };
                                        key_buf_len += 1;
                                    } else {
                                        key_overflow = true;
                                    }
                                }
                                pos += 1;
                                1usize
                            }
                            b'n' | b'r' | b't' => {
                                if reject_ws {
                                    bail!(
                                        "{label} must not contain ASCII whitespace (found escaped whitespace)"
                                    );
                                }
                                if is_object_key {
                                    key_overflow = true;
                                }
                                pos += 1;
                                1usize
                            }
                            b'u' => {
                                let Some(hex_slice) = bytes.get(pos + 1..pos + 5) else {
                                    bail!("truncated \\uXXXX escape in RevealedTurnsBundle JSON string");
                                };
                                let Some(code) = parse_hex4_u16(hex_slice) else {
                                    bail!("invalid \\uXXXX escape in RevealedTurnsBundle JSON string");
                                };
                                if reject_ws
                                    && matches!(code, 0x0009 | 0x000A | 0x000C | 0x000D | 0x0020)
                                {
                                    bail!(
                                        "{label} must not contain ASCII whitespace (found \\u{code:04x})"
                                    );
                                }
                                if is_object_key && !key_overflow {
                                    if code <= 0x007F && key_buf_len < key_buf.len() {
                                        key_buf[key_buf_len] = code as u8;
                                        key_buf_len += 1;
                                    } else {
                                        key_overflow = true;
                                    }
                                }
                                pos += 5;
                                if code <= 0x007F {
                                    1usize
                                } else if code <= 0x07FF || (0xD800..=0xDFFF).contains(&code) {
                                    2usize
                                } else {
                                    3usize
                                }
                            }
                            _ => {
                                bail!("invalid JSON escape sequence in RevealedTurnsBundle");
                            }
                        }
                    } else {
                        if reject_ws && (ch.is_ascii_whitespace() || ch == 0x0c) {
                            bail!("{label} must not contain ASCII whitespace");
                        }
                        if is_object_key && !key_overflow {
                            if key_buf_len < key_buf.len() {
                                key_buf[key_buf_len] = ch;
                                key_buf_len += 1;
                            } else {
                                key_overflow = true;
                            }
                        }
                        pos += 1;
                        1usize
                    };

                    let raw_len = pos - content_start;
                    if raw_len > max_raw {
                        bail!(
                            "{label} raw JSON token length ({raw_len} bytes) exceeds maximum allowed ({max_raw} bytes)"
                        );
                    }
                    unescaped_len = unescaped_len.saturating_add(delta);
                    if unescaped_len > max_unescaped {
                        bail!(
                            "{label} length ({unescaped_len} bytes) exceeds maximum allowed ({max_unescaped} bytes)"
                        );
                    }
                    if count_encoded {
                        cumulative_encoded_bytes = cumulative_encoded_bytes.saturating_add(delta);
                        if cumulative_encoded_bytes > MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES {
                            bail!(
                                "RevealedTurnsBundle cumulative encoded string bytes ({cumulative_encoded_bytes}) exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES} bytes)"
                            );
                        }
                    }
                }
                if !closed {
                    bail!("unterminated JSON string in RevealedTurnsBundle");
                }
                if is_object_key
                    && let Some(RawBundleContainer::Object {
                        kind,
                        expect_key,
                        expect_colon,
                        current_key,
                        ..
                    }) = stack.last_mut()
                {
                    *current_key = Some(if key_overflow {
                        RawBundleFieldKind::Unknown
                    } else {
                        classify_raw_bundle_key_for_object(*kind, &key_buf[..key_buf_len])
                    });
                    *expect_key = false;
                    *expect_colon = true;
                }
            }
            _ => {
                // Consume primitive JSON literal (number, true, false, null).
                pos += 1;
                while pos < bytes.len()
                    && !is_json_ascii_ws(bytes[pos])
                    && !matches!(bytes[pos], b',' | b'}' | b']' | b':' | b'"' | b'{' | b'[')
                {
                    pos += 1;
                }
            }
        }
    }

    if !seen_root {
        bail!("empty RevealedTurnsBundle JSON");
    }
    if !stack.is_empty() {
        bail!("unclosed JSON container in RevealedTurnsBundle");
    }

    Ok(())
}

fn deserialize_bounded_string<'de, D>(
    deserializer: D,
    max_len: usize,
    field_name: &'static str,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedStringVisitor {
        max_len: usize,
        field_name: &'static str,
    }

    impl Visitor<'_> for BoundedStringVisitor {
        type Value = String;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a string of at most {} bytes for {}",
                self.max_len, self.field_name
            )
        }

        fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            if v.len() > self.max_len {
                return Err(E::custom(format!(
                    "{} length ({} bytes) exceeds maximum allowed ({} bytes)",
                    self.field_name,
                    v.len(),
                    self.max_len
                )));
            }
            Ok(v.to_owned())
        }

        fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            if v.len() > self.max_len {
                return Err(E::custom(format!(
                    "{} length ({} bytes) exceeds maximum allowed ({} bytes)",
                    self.field_name,
                    v.len(),
                    self.max_len
                )));
            }
            Ok(v)
        }
    }

    deserializer.deserialize_string(BoundedStringVisitor {
        max_len,
        field_name,
    })
}

fn deserialize_bounded_b64_string<'de, D>(
    deserializer: D,
    max_encoded_len: usize,
    max_decoded_len: usize,
    field_name: &'static str,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedB64StringVisitor {
        max_encoded_len: usize,
        max_decoded_len: usize,
        field_name: &'static str,
    }

    impl BoundedB64StringVisitor {
        fn check<E: de::Error>(&self, v: &str) -> std::result::Result<(), E> {
            if v.len() > self.max_encoded_len {
                return Err(E::custom(format!(
                    "{} encoded length ({} bytes) exceeds remaining/maximum allowed ({} bytes)",
                    self.field_name,
                    v.len(),
                    self.max_encoded_len
                )));
            }
            if v.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(E::custom(format!(
                    "{} must not contain ASCII whitespace",
                    self.field_name
                )));
            }
            let decoded_est = base64_decoded_len_upper_bound(v);
            if decoded_est > self.max_decoded_len {
                return Err(E::custom(format!(
                    "{} decoded size ({decoded_est} bytes) exceeds remaining/maximum allowed ({} bytes)",
                    self.field_name, self.max_decoded_len
                )));
            }
            Ok(())
        }
    }

    impl Visitor<'_> for BoundedB64StringVisitor {
        type Value = String;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a non-whitespace base64 string of at most {} encoded bytes for {}",
                self.max_encoded_len, self.field_name
            )
        }

        fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.check::<E>(v)?;
            Ok(v.to_owned())
        }

        fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.check::<E>(&v)?;
            Ok(v)
        }
    }

    deserializer.deserialize_string(BoundedB64StringVisitor {
        max_encoded_len,
        max_decoded_len,
        field_name,
    })
}

fn deserialize_opt_bounded_string<'de, D>(
    deserializer: D,
    max_len: usize,
    field_name: &'static str,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptBoundedStringVisitor {
        max_len: usize,
        field_name: &'static str,
    }

    impl<'de> Visitor<'de> for OptBoundedStringVisitor {
        type Value = Option<String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "null or a string of at most {} bytes for {}",
                self.max_len, self.field_name
            )
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_some<D2>(self, deserializer: D2) -> std::result::Result<Self::Value, D2::Error>
        where
            D2: Deserializer<'de>,
        {
            deserialize_bounded_string(deserializer, self.max_len, self.field_name).map(Some)
        }
    }

    deserializer.deserialize_option(OptBoundedStringVisitor {
        max_len,
        field_name,
    })
}

fn deserialize_bounded_protocol<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string(deserializer, MAX_PROTOCOL_FIELD_LEN, "protocol")
}

fn deserialize_bounded_hex_digest<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string(deserializer, MAX_HEX_DIGEST_FIELD_LEN, "sha384_hex")
}

fn deserialize_bounded_request_line<'de, D>(
    deserializer: D,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string(deserializer, MAX_LEAF_REQUEST_LINE_BYTES, "request_line")
}

fn deserialize_bounded_canonical_model<'de, D>(
    deserializer: D,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string(
        deserializer,
        MAX_CANONICAL_MODEL_FIELD_LEN,
        "canonical_model",
    )
}

fn deserialize_bounded_reasoning_effort<'de, D>(
    deserializer: D,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string(
        deserializer,
        MAX_REASONING_EFFORT_FIELD_LEN,
        "reasoning_effort",
    )
}

fn deserialize_bounded_body_b64<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_b64_string(
        deserializer,
        MAX_TURN_BODY_B64_BYTES,
        MAX_TURN_BODY_DECOMPRESSED_BYTES,
        "turn_body_b64",
    )
}

fn deserialize_opt_bounded_body_utf8<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_opt_bounded_string(
        deserializer,
        MAX_TURN_BODY_DECOMPRESSED_BYTES,
        "turn_body_utf8",
    )
}

fn deserialize_bounded_merkle_steps<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<MerkleProofStep>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedStepsVisitor;

    impl<'de> Visitor<'de> for BoundedStepsVisitor {
        type Value = Vec<MerkleProofStep>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a sequence of at most {MAX_MERKLE_PROOF_STEPS} MerkleProofStep entries"
            )
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let cap = seq.size_hint().unwrap_or(0).min(MAX_MERKLE_PROOF_STEPS);
            let mut steps = Vec::with_capacity(cap);
            loop {
                if steps.len() >= MAX_MERKLE_PROOF_STEPS {
                    if seq.next_element::<de::IgnoredAny>()?.is_some() {
                        return Err(de::Error::custom(format!(
                            "MerkleProof steps length exceeds maximum allowed ({MAX_MERKLE_PROOF_STEPS})"
                        )));
                    }
                    break;
                }
                let Some(step) = seq.next_element::<MerkleProofStep>()? else {
                    break;
                };
                steps.push(step);
            }
            Ok(steps)
        }
    }

    deserializer.deserialize_seq(BoundedStepsVisitor)
}

/// [R8-NS-M11] Bounded sequence deserializer for [`LocalAuditArchive::turns`] that stops
/// immediately at [`MAX_SUMMARY_TURNS`] BEFORE allocating or deserializing entries past the cap.
fn deserialize_bounded_local_audit_turns<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<LocalAuditTurnEntry>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedLocalAuditTurnsVisitor;

    impl<'de> Visitor<'de> for BoundedLocalAuditTurnsVisitor {
        type Value = Vec<LocalAuditTurnEntry>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a sequence of at most {MAX_SUMMARY_TURNS} LocalAuditTurnEntry entries"
            )
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let cap = seq.size_hint().unwrap_or(0).min(256);
            let mut turns = Vec::with_capacity(cap);
            loop {
                if turns.len() >= MAX_SUMMARY_TURNS {
                    if seq.next_element::<de::IgnoredAny>()?.is_some() {
                        return Err(de::Error::custom(format!(
                            "LocalAuditArchive turn count exceeds maximum allowed ({MAX_SUMMARY_TURNS})"
                        )));
                    }
                    break;
                }
                let Some(entry) = seq.next_element::<LocalAuditTurnEntry>()? else {
                    break;
                };
                turns.push(entry);
            }
            Ok(turns)
        }
    }

    deserializer.deserialize_seq(BoundedLocalAuditTurnsVisitor)
}

struct RemainingBundleBudget {
    remaining_decoded_bytes: usize,
    remaining_encoded_bytes: usize,
}

impl RemainingBundleBudget {
    fn deduct_encoded<E: de::Error>(&mut self, bytes: usize, label: &str) -> std::result::Result<(), E> {
        if bytes > self.remaining_encoded_bytes {
            return Err(E::custom(format!(
                "RevealedTurnsBundle cumulative encoded string bytes exceeded while parsing {label} \
                 ({bytes} bytes > {} remaining of {MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES} bytes)",
                self.remaining_encoded_bytes
            )));
        }
        self.remaining_encoded_bytes -= bytes;
        Ok(())
    }
}

struct BoundedB64FieldSeed {
    max_encoded_len: usize,
    max_decoded_len: usize,
    field_name: &'static str,
}

impl<'de> DeserializeSeed<'de> for BoundedB64FieldSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_b64_string(
            deserializer,
            self.max_encoded_len,
            self.max_decoded_len,
            self.field_name,
        )
    }
}

struct OptBoundedUtf8FieldSeed {
    max_len: usize,
    field_name: &'static str,
}

impl<'de> DeserializeSeed<'de> for OptBoundedUtf8FieldSeed {
    type Value = Option<String>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_opt_bounded_string(deserializer, self.max_len, self.field_name)
    }
}

struct RevealedTurnSeed<'a> {
    budget: &'a mut RemainingBundleBudget,
}

impl<'de> DeserializeSeed<'de> for RevealedTurnSeed<'_> {
    type Value = RevealedTurn;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum TurnField {
            Leaf,
            MerkleProof,
            RequestBodyB64,
            ResponseBodyB64,
            RequestBodyUtf8,
            ResponseBodyUtf8,
            #[serde(other)]
            Ignore,
        }

        struct TurnMapVisitor<'a> {
            budget: &'a mut RemainingBundleBudget,
        }

        impl<'de> Visitor<'de> for TurnMapVisitor<'_> {
            type Value = RevealedTurn;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a RevealedTurn JSON object within cumulative bundle bounds")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut leaf: Option<TurnLeafRecord> = None;
                let mut merkle_proof: Option<MerkleProof> = None;
                let mut request_body_b64: Option<String> = None;
                let mut response_body_b64: Option<String> = None;
                let mut request_body_utf8: Option<Option<String>> = None;
                let mut response_body_utf8: Option<Option<String>> = None;

                let mut turn_req_decoded: usize = 0;
                let mut turn_resp_decoded: usize = 0;

                while let Some(key) = map.next_key::<TurnField>()? {
                    match key {
                        TurnField::Leaf => {
                            if leaf.is_some() {
                                return Err(de::Error::duplicate_field("leaf"));
                            }
                            let rec = map.next_value::<TurnLeafRecord>()?;
                            let leaf_bytes = rec
                                .request_line
                                .len()
                                .saturating_add(rec.request_body_sha384.len())
                                .saturating_add(rec.response_body_sha384.len())
                                .saturating_add(rec.canonical_model.len())
                                .saturating_add(rec.reasoning_effort.len())
                                .saturating_add(rec.tool_calls_digest_sha384.len());
                            self.budget.deduct_encoded::<A::Error>(leaf_bytes, "leaf")?;
                            leaf = Some(rec);
                        }
                        TurnField::MerkleProof => {
                            if merkle_proof.is_some() {
                                return Err(de::Error::duplicate_field("merkle_proof"));
                            }
                            let proof = map.next_value::<MerkleProof>()?;
                            let proof_bytes: usize = proof
                                .steps
                                .iter()
                                .map(|s| s.sibling_sha384_hex.len())
                                .sum();
                            self.budget
                                .deduct_encoded::<A::Error>(proof_bytes, "merkle_proof")?;
                            merkle_proof = Some(proof);
                        }
                        TurnField::RequestBodyB64 => {
                            if request_body_b64.is_some() {
                                return Err(de::Error::duplicate_field("request_body_b64"));
                            }
                            let max_enc =
                                MAX_TURN_BODY_B64_BYTES.min(self.budget.remaining_encoded_bytes);
                            let max_dec = MAX_TURN_BODY_DECOMPRESSED_BYTES.min(
                                self.budget
                                    .remaining_decoded_bytes
                                    .saturating_sub(turn_resp_decoded),
                            );
                            let val = map.next_value_seed(BoundedB64FieldSeed {
                                max_encoded_len: max_enc,
                                max_decoded_len: max_dec,
                                field_name: "request_body_b64",
                            })?;
                            self.budget
                                .deduct_encoded::<A::Error>(val.len(), "request_body_b64")?;
                            turn_req_decoded =
                                turn_req_decoded.max(base64_decoded_len_upper_bound(&val));
                            request_body_b64 = Some(val);
                        }
                        TurnField::ResponseBodyB64 => {
                            if response_body_b64.is_some() {
                                return Err(de::Error::duplicate_field("response_body_b64"));
                            }
                            let max_enc =
                                MAX_TURN_BODY_B64_BYTES.min(self.budget.remaining_encoded_bytes);
                            let max_dec = MAX_TURN_BODY_DECOMPRESSED_BYTES.min(
                                self.budget
                                    .remaining_decoded_bytes
                                    .saturating_sub(turn_req_decoded),
                            );
                            let val = map.next_value_seed(BoundedB64FieldSeed {
                                max_encoded_len: max_enc,
                                max_decoded_len: max_dec,
                                field_name: "response_body_b64",
                            })?;
                            self.budget
                                .deduct_encoded::<A::Error>(val.len(), "response_body_b64")?;
                            turn_resp_decoded =
                                turn_resp_decoded.max(base64_decoded_len_upper_bound(&val));
                            response_body_b64 = Some(val);
                        }
                        TurnField::RequestBodyUtf8 => {
                            if request_body_utf8.is_some() {
                                return Err(de::Error::duplicate_field("request_body_utf8"));
                            }
                            let max_dec = MAX_TURN_BODY_DECOMPRESSED_BYTES.min(
                                self.budget
                                    .remaining_decoded_bytes
                                    .saturating_sub(turn_resp_decoded),
                            );
                            let max_len = max_dec.min(self.budget.remaining_encoded_bytes);
                            let val = map.next_value_seed(OptBoundedUtf8FieldSeed {
                                max_len,
                                field_name: "request_body_utf8",
                            })?;
                            if let Some(ref s) = val {
                                self.budget
                                    .deduct_encoded::<A::Error>(s.len(), "request_body_utf8")?;
                                turn_req_decoded = turn_req_decoded.max(s.len());
                            }
                            request_body_utf8 = Some(val);
                        }
                        TurnField::ResponseBodyUtf8 => {
                            if response_body_utf8.is_some() {
                                return Err(de::Error::duplicate_field("response_body_utf8"));
                            }
                            let max_dec = MAX_TURN_BODY_DECOMPRESSED_BYTES.min(
                                self.budget
                                    .remaining_decoded_bytes
                                    .saturating_sub(turn_req_decoded),
                            );
                            let max_len = max_dec.min(self.budget.remaining_encoded_bytes);
                            let val = map.next_value_seed(OptBoundedUtf8FieldSeed {
                                max_len,
                                field_name: "response_body_utf8",
                            })?;
                            if let Some(ref s) = val {
                                self.budget
                                    .deduct_encoded::<A::Error>(s.len(), "response_body_utf8")?;
                                turn_resp_decoded = turn_resp_decoded.max(s.len());
                            }
                            response_body_utf8 = Some(val);
                        }
                        TurnField::Ignore => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let turn_decoded = turn_req_decoded.saturating_add(turn_resp_decoded);
                if turn_decoded > self.budget.remaining_decoded_bytes {
                    return Err(de::Error::custom(format!(
                        "RevealedTurnsBundle cumulative decoded body bytes exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} bytes)"
                    )));
                }
                self.budget.remaining_decoded_bytes -= turn_decoded;

                Ok(RevealedTurn {
                    leaf: leaf.ok_or_else(|| de::Error::missing_field("leaf"))?,
                    merkle_proof: merkle_proof
                        .ok_or_else(|| de::Error::missing_field("merkle_proof"))?,
                    request_body_b64: request_body_b64
                        .ok_or_else(|| de::Error::missing_field("request_body_b64"))?,
                    response_body_b64: response_body_b64
                        .ok_or_else(|| de::Error::missing_field("response_body_b64"))?,
                    request_body_utf8: request_body_utf8.flatten(),
                    response_body_utf8: response_body_utf8.flatten(),
                })
            }
        }

        const FIELDS: &[&str] = &[
            "leaf",
            "merkle_proof",
            "request_body_b64",
            "response_body_b64",
            "request_body_utf8",
            "response_body_utf8",
        ];
        deserializer.deserialize_struct("RevealedTurn", FIELDS, TurnMapVisitor { budget: self.budget })
    }
}

fn deserialize_bounded_revealed_turns<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<RevealedTurn>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedRevealedTurnsVisitor;

    impl<'de> Visitor<'de> for BoundedRevealedTurnsVisitor {
        type Value = Vec<RevealedTurn>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a sequence of at most {MAX_SUMMARY_TURNS} RevealedTurn entries within \
                 {MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} decoded body bytes and \
                 {MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES} encoded string bytes"
            )
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let cap = seq.size_hint().unwrap_or(0).min(256);
            let mut turns = Vec::with_capacity(cap);
            let mut budget = RemainingBundleBudget {
                remaining_decoded_bytes: MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES,
                remaining_encoded_bytes: MAX_REVEAL_BUNDLE_TOTAL_ENCODED_BYTES,
            };
            loop {
                if turns.len() >= MAX_SUMMARY_TURNS {
                    if seq.next_element::<de::IgnoredAny>()?.is_some() {
                        return Err(de::Error::custom(format!(
                            "RevealedTurnsBundle revealed_turns exceeds maximum allowed ({MAX_SUMMARY_TURNS})"
                        )));
                    }
                    break;
                }
                // [R7-N-M7] Pass the live remaining decoded & encoded budgets via `DeserializeSeed`
                // so EVERY field of the next turn is rejected BEFORE materializing strings!
                let Some(turn) = seq.next_element_seed(RevealedTurnSeed {
                    budget: &mut budget,
                })?
                else {
                    break;
                };
                turns.push(turn);
            }
            Ok(turns)
        }
    }

    deserializer.deserialize_seq(BoundedRevealedTurnsVisitor)
}

/// Computes the exact decoded byte length of a strict non-whitespace standard base64 string
/// WITHOUT heap allocation (`[R7-N-M7]`: strictly rejects ASCII whitespace).
fn base64_decoded_len_no_alloc(input: &str) -> Result<usize> {
    if input.as_bytes().iter().any(u8::is_ascii_whitespace) {
        bail!("base64 input must not contain ASCII whitespace");
    }
    if !input.len().is_multiple_of(4) {
        bail!("invalid base64 length {}", input.len());
    }
    Ok(base64_decoded_len_upper_bound(input))
}

/// Callers have already rejected whitespace. Count padding without rescanning the body.
fn base64_decoded_len_upper_bound(input: &str) -> usize {
    let padding = if !input.len().is_multiple_of(4) {
        0
    } else if input.ends_with("==") {
        2
    } else {
        usize::from(input.ends_with('='))
    };
    input.len().div_ceil(4) * 3 - padding
}

/// Parses an RFC 8878 §3.1.1.1 Zstandard frame header (if present) and returns its declared
/// `Frame_Content_Size` BEFORE allocating or decompressing. Returns `None` if the frame uses
/// streaming mode without a declared content size or is not a standard Zstandard frame.
fn zstd_declared_frame_content_size(input: &[u8]) -> Option<u64> {
    const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
    if input.len() < 5 || input[..4] != ZSTD_MAGIC {
        return None;
    }
    let fhd = input[4];
    let fcs_flag = (fhd >> 6) & 0x03;
    let single_segment = (fhd >> 5) & 0x01;
    let dict_id_flag = fhd & 0x03;

    let window_desc_len = if single_segment == 1 { 0usize } else { 1usize };
    let dict_id_len = match dict_id_flag {
        0 => 0usize,
        1 => 1usize,
        2 => 2usize,
        3 => 4usize,
        _ => unreachable!(),
    };
    let fcs_off = 5 + window_desc_len + dict_id_len;

    match (fcs_flag, single_segment) {
        (0, 0) => None,
        (0, 1) => input.get(fcs_off).map(|&b| u64::from(b)),
        (1, _) => {
            let slice = input.get(fcs_off..fcs_off + 2)?;
            let raw = u16::from_le_bytes([slice[0], slice[1]]);
            Some(u64::from(raw) + 256)
        }
        (2, _) => {
            let slice = input.get(fcs_off..fcs_off + 4)?;
            Some(u64::from(u32::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3],
            ])))
        }
        (3, _) => {
            let slice = input.get(fcs_off..fcs_off + 8)?;
            Some(u64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]))
        }
        _ => unreachable!(),
    }
}

fn decode_sha384_hex(s: &str) -> Result<[u8; 48]> {
    if s.len() != 96 {
        bail!("expected 96 hex chars (48 bytes) for SHA-384, got {}", s.len());
    }
    if !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("SHA-384 hex digest must be canonical lowercase [0-9a-f]");
    }
    let mut out = [0u8; 48];
    hex::decode_to_slice(s, &mut out).context("SHA-384 hex decode failed")?;
    Ok(out)
}

fn canonicalize_dir_allowing_missing(dir: &Path) -> Result<PathBuf> {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    match fs::canonicalize(dir) {
        Ok(canon) => Ok(canon),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let abs = if dir.is_absolute() {
                dir.to_path_buf()
            } else {
                std::env::current_dir()
                    .context("failed to determine current working directory")?
                    .join(dir)
            };
            let mut resolved = PathBuf::new();
            let mut existing = true;
            for comp in abs.components() {
                match comp {
                    Component::Prefix(p) => resolved.push(p.as_os_str()),
                    Component::RootDir => resolved.push(comp.as_os_str()),
                    Component::CurDir => {}
                    Component::ParentDir => {
                        if existing {
                            match fs::canonicalize(resolved.join("..")) {
                                Ok(canon) => resolved = canon,
                                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                                    existing = false;
                                    resolved.pop();
                                }
                                Err(err) => {
                                    return Err(err).with_context(|| {
                                        format!(
                                            "failed to canonicalize parent directory of {}",
                                            resolved.display()
                                        )
                                    });
                                }
                            }
                        } else {
                            resolved.pop();
                            if let Ok(canon) = fs::canonicalize(&resolved) {
                                resolved = canon;
                                existing = true;
                            }
                        }
                    }
                    Component::Normal(seg) => {
                        resolved.push(seg);
                        if existing {
                            match fs::canonicalize(&resolved) {
                                Ok(canon) => resolved = canon,
                                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                                    existing = false;
                                }
                                Err(err) => {
                                    return Err(err).with_context(|| {
                                        format!(
                                            "failed to canonicalize directory {}",
                                            resolved.display()
                                        )
                                    });
                                }
                            }
                        }
                    }
                }
            }
            Ok(resolved)
        }
        Err(e) => Err(e)
            .with_context(|| format!("failed to canonicalize parent directory {}", dir.display())),
    }
}

fn split_canonical_parent_and_name(path: &Path) -> Result<(PathBuf, Option<std::ffi::OsString>)> {
    match path.file_name() {
        Some(name) => {
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let canon_parent = canonicalize_dir_allowing_missing(parent)?;
            Ok((canon_parent, Some(name.to_os_string())))
        }
        None => {
            let canon = canonicalize_dir_allowing_missing(path)?;
            Ok((canon, None))
        }
    }
}

/// [R10-NS-M5] Compares canonical/existing parent directories for target aliasing:
/// - On Unix, compares existing parent directories by `(dev, ino)` via `fs::metadata` (catching
///   Linux bind-mount aliases of absent destinations without falsely folding distinct directories
///   on case-sensitive macOS APFS volumes), and for missing parent suffixes compares nearest
///   existing ancestor `(dev, ino)` plus missing suffix components.
/// - On Windows, compares canonical parent paths case-insensitively.
fn parent_dirs_match_for_alias(parent_a: &Path, parent_b: &Path) -> bool {
    if parent_a == parent_b {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(parent_a), fs::metadata(parent_b)) {
            return ma.dev() == mb.dev() && ma.ino() == mb.ino();
        }
        if let (Some((id_a, suffix_a)), Some((id_b, suffix_b))) = (
            split_existing_dir_identity_and_missing_suffix(parent_a),
            split_existing_dir_identity_and_missing_suffix(parent_b),
        ) {
            if id_a != id_b || suffix_a.len() != suffix_b.len() {
                return false;
            }
            if !dir_is_case_sensitive(parent_a) {
                return suffix_a.iter().zip(suffix_b.iter()).all(|(sa, sb)| {
                    sa.to_string_lossy()
                        .eq_ignore_ascii_case(&sb.to_string_lossy())
                });
            }
            return suffix_a == suffix_b;
        }
        false
    }
    #[cfg(not(unix))]
    {
        #[cfg(target_os = "windows")]
        {
            parent_a
                .to_string_lossy()
                .eq_ignore_ascii_case(&parent_b.to_string_lossy())
        }
        #[cfg(not(target_os = "windows"))]
        {
            false
        }
    }
}

fn same_target_with_parents(
    parent_a: &Path,
    name_a: Option<&std::ffi::OsStr>,
    parent_b: &Path,
    name_b: Option<&std::ffi::OsStr>,
) -> bool {
    if !parent_dirs_match_for_alias(parent_a, parent_b) {
        return false;
    }
    if !dir_is_case_sensitive(parent_a) {
        match (name_a, name_b) {
            (Some(na), Some(nb)) => {
                #[cfg(unix)]
                {
                    use std::os::unix::ffi::OsStrExt as _;
                    let ba = na.as_bytes();
                    let bb = nb.as_bytes();
                    ba.len() == bb.len()
                        && ba
                            .iter()
                            .zip(bb.iter())
                            .all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase())
                }
                #[cfg(not(unix))]
                {
                    na.to_string_lossy()
                        .eq_ignore_ascii_case(&nb.to_string_lossy())
                }
            }
            (None, None) => true,
            _ => false,
        }
    } else {
        name_a == name_b
    }
}

/// Returns `true` if `a` and `b` refer to the same target file path, catching lexical aliases
/// (such as `./audit.enc` vs `audit.enc` or `sub/../audit.enc` vs `audit.enc`), symlinked or
/// bind-mounted parent directories (`(dev, ino)` on Unix), and existing hard-linked files sharing
/// `(dev, ino)`.
pub fn paths_refer_to_same_target(a: &Path, b: &Path) -> Result<bool> {
    if a == b {
        return Ok(true);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(ma), Ok(mb)) = (fs::symlink_metadata(a), fs::symlink_metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return Ok(true);
            }
            if !ma.file_type().is_symlink() && !mb.file_type().is_symlink() {
                return Ok(false);
            }
        }
        // Also compare resolved target inodes so a symlink pointing at a protected target
        // (e.g. a registry `.lock` file) is detected as an alias.
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b))
            && ma.dev() == mb.dev()
            && ma.ino() == mb.ino()
        {
            return Ok(true);
        }
    }

    let (parent_a, name_a) = split_canonical_parent_and_name(a)?;
    let (parent_b, name_b) = split_canonical_parent_and_name(b)?;
    Ok(same_target_with_parents(
        &parent_a,
        name_a.as_deref(),
        &parent_b,
        name_b.as_deref(),
    ))
}

/// [R14-M1 + R14-M2] Returns `true` ONLY when `a` and `b` name the exact same directory entry:
/// matching parent directory identity (`(dev, ino)` on Unix via [`parent_dirs_match_for_alias`])
/// AND matching directory-entry basename via [`names_match_in_dir`] (accounting for
/// case-insensitive volumes and APFS NFC/NFD spelling aliases while REJECTING distinct hard-link
/// names even when they share the same inode!).
#[cfg_attr(not(unix), allow(dead_code))]
fn paths_refer_to_same_dir_entry(a: &Path, b: &Path) -> Result<bool> {
    let (parent_a, Some(name_a)) = split_canonical_parent_and_name(a)? else {
        return Ok(false);
    };
    let (parent_b, Some(name_b)) = split_canonical_parent_and_name(b)? else {
        return Ok(false);
    };
    if !parent_dirs_match_for_alias(&parent_a, &parent_b) {
        return Ok(false);
    }
    if name_a == name_b {
        return Ok(true);
    }
    if let (Some(sa), Some(sb)) = (name_a.to_str(), name_b.to_str()) {
        return Ok(names_match_in_dir(&parent_a, sa, sb));
    }
    if !dir_is_case_sensitive(&parent_a) {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt as _;
            let ba = name_a.as_bytes();
            let bb = name_b.as_bytes();
            return Ok(ba.len() == bb.len()
                && ba
                    .iter()
                    .zip(bb.iter())
                    .all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase()));
        }
        #[cfg(not(unix))]
        {
            return Ok(name_a
                .to_string_lossy()
                .eq_ignore_ascii_case(&name_b.to_string_lossy()));
        }
    }
    Ok(false)
}

/// [R15-L2] Rejects raw directory-form path suffixes (empty, trailing path separator `/`, or
/// trailing `.` / `..` component such as `foo/`, `foo/.`, `foo/..`, `foo/./`) BEFORE `Path::file_name()`
/// normalizes them away into a synthetic regular file basename.
fn path_has_directory_form_suffix(path: &Path) -> bool {
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes()
    };
    #[cfg(not(unix))]
    let owned = path.to_string_lossy();
    #[cfg(not(unix))]
    let bytes = owned.as_bytes();

    if bytes.is_empty() {
        return true;
    }
    let is_sep = |b: u8| b == b'/' || (cfg!(windows) && b == b'\\');
    if is_sep(*bytes.last().unwrap()) {
        return true;
    }
    let last_comp = match bytes.iter().rposition(|&b| is_sep(b)) {
        Some(idx) => &bytes[idx + 1..],
        None => bytes,
    };
    matches!(last_comp, b"." | b"..")
}

fn validate_private_write_target(path: &Path, label: &str) -> Result<()> {
    if path_has_directory_form_suffix(path) || path.file_name().is_none() {
        bail!(
            "refusing to write {label} to directory-form path without a regular file name: {}",
            path.display()
        );
    }

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to write {label} to symlink: {}", path.display());
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to write {label} to non-regular file: {}",
                    path.display()
                );
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| format!("failed to stat {label} at {}", path.display()));
        }
    }

    Ok(())
}

struct StagedPrivateFile {
    #[cfg(unix)]
    parent_dir_file: fs::File,
    #[cfg(unix)]
    parent_path: PathBuf,
    #[cfg(unix)]
    tmp_name: CString,
    #[cfg(unix)]
    dst_name: CString,
    #[cfg(unix)]
    staged_inode: (u64, u64),
    tmp_path: PathBuf,
    committed: bool,
}

#[cfg_attr(not(unix), allow(dead_code))]
enum StagedCommitOutcome {
    Committed,
    PreRenameErr(anyhow::Error),
    PostRenameSyncErr(anyhow::Error),
}

impl StagedPrivateFile {
    #[cfg(test)]
    fn disarm_drop_for_sigkill_test(&mut self) {
        self.committed = true;
    }

    /// [R13-H5] Verifies through the retained `parent_dir_file` (`dirfd`) that `tmp_name` still
    /// refers to the exact `(st_dev, st_ino)` regular file we created, `fchmod(0600)`ed, and
    /// `fsync`ed before publishing it into `dst_name`.
    #[cfg(unix)]
    fn verify_staged_inode(&self, label: &str) -> Result<()> {
        use std::os::fd::AsRawFd as _;
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `parent_dir_file` is an open directory fd, `tmp_name` is NUL-terminated,
        // and `st` is writable memory.
        let rc = unsafe {
            libc::fstatat(
                self.parent_dir_file.as_raw_fd(),
                self.tmp_name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to fstatat staged {label} {} before commit",
                    self.tmp_path.display()
                )
            });
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            bail!(
                "staged {label} {} is no longer a regular file before commit",
                self.tmp_path.display()
            );
        }
        let current_inode = (st.st_dev as u64, st.st_ino as u64);
        if current_inode != self.staged_inode {
            bail!(
                "staged {label} {} was replaced before commit (expected inode {:?}, found {:?})",
                self.tmp_path.display(),
                self.staged_inode,
                current_inode
            );
        }
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        let mode = st.st_mode & 0o7777;
        if st.st_uid != euid || mode != 0o600 || st.st_nlink != 1 {
            bail!(
                "staged {label} {} metadata changed before commit (uid={}, euid={euid}, mode={mode:04o}, nlink={})",
                self.tmp_path.display(),
                st.st_uid,
                st.st_nlink
            );
        }
        Ok(())
    }

    /// [R13-H5] Atomically renames `tmp_name -> dst_name` directly through the retained
    /// `parent_dir_file` (`renameat`) after verifying `staged_inode` via `fstatat`.
    #[cfg(unix)]
    fn rename_into_place_in_retained_dir(&mut self, target: &Path, label: &str) -> Result<()> {
        use std::os::fd::AsRawFd as _;
        self.verify_staged_inode(label)?;
        let dir_fd = self.parent_dir_file.as_raw_fd();
        // SAFETY: `dir_fd` is an open directory fd and both names are NUL-terminated.
        let rc = unsafe {
            libc::renameat(
                dir_fd,
                self.tmp_name.as_ptr(),
                dir_fd,
                self.dst_name.as_ptr(),
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to atomically renameat {label} from {} to {}",
                    self.tmp_path.display(),
                    target.display()
                )
            });
        }
        self.committed = true;
        Ok(())
    }

    /// [R8-NS-M2 + R11-NS-M4 + R13-H5] Commits the staged file via `fstatat` inode verification +
    /// `renameat` + `fsync` directly through the retained parent directory descriptor, explicitly
    /// distinguishing pre-rename failures from post-rename parent `fsync` failures (indeterminate
    /// durability where the rename has ALREADY taken effect on disk).
    /// Fails closed with [`io::ErrorKind::Unsupported`] on non-Unix platforms.
    fn commit_detailed(
        #[cfg_attr(not(unix), allow(unused_mut))] mut self,
        target: &Path,
        label: &str,
        #[cfg(test)] fail_post_rename_sync: bool,
    ) -> StagedCommitOutcome {
        #[cfg(not(unix))]
        {
            #[cfg(test)]
            let _ = fail_post_rename_sync;
            let _ = label;
            return StagedCommitOutcome::PreRenameErr(unsupported_non_unix_private_write_err(
                target,
                "atomically commit private file",
            ));
        }

        #[cfg(unix)]
        {
            if let Err(err) = self.rename_into_place_in_retained_dir(target, label) {
                return StagedCommitOutcome::PreRenameErr(err);
            }

            #[cfg(test)]
            if fail_post_rename_sync {
                return StagedCommitOutcome::PostRenameSyncErr(anyhow!(
                    "injected post-rename parent directory fsync failure for {label} at {}",
                    target.display()
                ));
            }

            if let Err(err) = sync_dir_file(&self.parent_dir_file, &self.parent_path, label) {
                return StagedCommitOutcome::PostRenameSyncErr(err);
            }

            StagedCommitOutcome::Committed
        }
    }

    fn commit(self, target: &Path, label: &str) -> Result<()> {
        match self.commit_detailed(
            target,
            label,
            #[cfg(test)]
            false,
        ) {
            StagedCommitOutcome::Committed => Ok(()),
            StagedCommitOutcome::PreRenameErr(err)
            | StagedCommitOutcome::PostRenameSyncErr(err) => Err(err),
        }
    }
}

impl Drop for StagedPrivateFile {
    fn drop(&mut self) {
        if !self.committed {
            #[cfg(unix)]
            {
                use std::os::fd::AsRawFd as _;
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                // SAFETY: `parent_dir_file` is an open directory fd, `tmp_name` is NUL-terminated.
                let rc = unsafe {
                    libc::fstatat(
                        self.parent_dir_file.as_raw_fd(),
                        self.tmp_name.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if rc == 0
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFREG
                    && (st.st_dev as u64, st.st_ino as u64) == self.staged_inode
                {
                    // SAFETY: `parent_dir_file` is an open directory fd, `tmp_name` is NUL-terminated.
                    unsafe {
                        libc::unlinkat(
                            self.parent_dir_file.as_raw_fd(),
                            self.tmp_name.as_ptr(),
                            0,
                        );
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = fs::remove_file(&self.tmp_path);
            }
        }
    }
}

#[cfg(unix)]
fn generate_restore_tmp_name(dst_name_os: &std::ffi::OsStr, label: &str) -> Result<String> {
    let safe_prefix: String = dst_name_os
        .to_str()
        .map(|s| {
            s.chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
                .take(32)
                .collect::<String>()
        })
        .filter(|s| !s.is_empty() && s != "." && s != "..")
        .unwrap_or_else(|| "noldor-restore".to_string());
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow!("OS CSPRNG failed for {label} restore temp suffix"))?;
    Ok(format!(
        ".{safe_prefix}.restore-{}-{}",
        std::process::id(),
        hex::encode(nonce)
    ))
}

#[cfg(unix)]
fn generate_backup_dir_name() -> Result<String> {
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow!("OS CSPRNG failed for backup generation directory"))?;
    Ok(format!(
        ".conn-backup-{}-{}",
        std::process::id(),
        hex::encode(nonce)
    ))
}

#[cfg(unix)]
fn generate_immutable_gen_dir_name(stem: &str) -> Result<String> {
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow!("OS CSPRNG failed for immutable generation directory"))?;
    Ok(format!(
        ".{stem}.gen-{}-{}",
        std::process::id(),
        hex::encode(nonce)
    ))
}

#[cfg(unix)]
fn generate_staged_tmp_name(dst_name_os: &std::ffi::OsStr, label: &str) -> Result<String> {
    // Sanitize prefix to safe ASCII characters (max 32 chars) so valid Unix target basenames
    // containing `\` or non-UTF-8 bytes produce clean marker-safe staging filenames.
    let safe_prefix: String = dst_name_os
        .to_str()
        .map(|s| {
            s.chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
                .take(32)
                .collect::<String>()
        })
        .filter(|s| !s.is_empty() && s != "." && s != "..")
        .unwrap_or_else(|| "noldor-private".to_string());
    let mut rand_suffix = [0u8; 16];
    SystemRandom::new()
        .fill(&mut rand_suffix)
        .map_err(|_| anyhow!("OS CSPRNG failed for {label} temp file suffix"))?;
    Ok(format!(
        ".{safe_prefix}.tmp-{}-{}",
        std::process::id(),
        hex::encode(rand_suffix)
    ))
}

/// [R14-H3 + R14-M3] Stages a private `0o600` ACL-free temporary file using a pre-chosen filename
/// directly inside an ALREADY-PINNED, verified parent directory descriptor (`parent_dir_file`),
/// NEVER reopening the parent pathname!
#[cfg(unix)]
fn stage_private_temp_file_in_pinned_dir(
    parent_dir_file: &fs::File,
    parent_path: &Path,
    dst_name: CString,
    tmp_name_str: String,
    data: &[u8],
    label: &str,
) -> Result<StagedPrivateFile> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    let cloned_parent = parent_dir_file.try_clone().with_context(|| {
        format!(
            "failed to duplicate pinned parent directory descriptor {} for {label}",
            parent_path.display()
        )
    })?;
    let c_tmp_name = CString::new(tmp_name_str.as_str()).map_err(|_| {
        anyhow!(
            "temporary {label} file name contains NUL byte: {}",
            tmp_name_str
        )
    })?;
    let tmp_path = parent_path.join(&tmp_name_str);

    // SAFETY: `cloned_parent` is a verified ACL-free open directory fd, `c_tmp_name` is
    // NUL-terminated, and variadic mode is promoted to `libc::c_uint`.
    let tmp_fd = unsafe {
        libc::openat(
            cloned_parent.as_raw_fd(),
            c_tmp_name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if tmp_fd < 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to create temporary {label} file at {}",
                tmp_path.display()
            )
        });
    }
    // SAFETY: `tmp_fd` was just returned by `libc::openat` and is exclusively owned here.
    let mut file = unsafe { fs::File::from_raw_fd(tmp_fd) };
    let staged_meta = match file.metadata() {
        Ok(m) => m,
        Err(err) => {
            drop(file);
            // SAFETY: `cloned_parent` is valid and `c_tmp_name` is NUL-terminated.
            unsafe {
                libc::unlinkat(cloned_parent.as_raw_fd(), c_tmp_name.as_ptr(), 0);
            }
            return Err(err).with_context(|| {
                format!(
                    "failed to fstat temporary {label} file at {}",
                    tmp_path.display()
                )
            });
        }
    };
    let staged = StagedPrivateFile {
        parent_dir_file: cloned_parent,
        parent_path: parent_path.to_path_buf(),
        tmp_name: c_tmp_name,
        dst_name,
        staged_inode: (staged_meta.dev(), staged_meta.ino()),
        tmp_path,
        committed: false,
    };

    // [R11-NS-H3 + R12-NS-H2] Enforce 0o600 via fchmod and verify/clear any extended ACL
    // BEFORE writing secret bytes into the staging file.
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .with_context(|| {
            format!(
                "failed to fchmod 0600 temporary {label} file at {}",
                staged.tmp_path.display()
            )
        })?;
    clear_and_verify_no_unsafe_acl_on_fd(file.as_raw_fd(), &staged.tmp_path, label, false)?;

    file.write_all(data).with_context(|| {
        format!(
            "failed to write temporary {label} file at {}",
            staged.tmp_path.display()
        )
    })?;

    file.sync_all().with_context(|| {
        format!(
            "failed to fsync temporary {label} file at {}",
            staged.tmp_path.display()
        )
    })?;
    drop(file);

    Ok(staged)
}

fn stage_private_temp_file(path: &Path, data: &[u8], label: &str) -> Result<StagedPrivateFile> {
    #[cfg(not(unix))]
    {
        let _ = (data, label);
        Err(unsupported_non_unix_private_write_err(
            path,
            "stage private temporary file",
        ))
    }

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;

        validate_private_write_target(path, label)?;

        let dst_name_os = path.file_name().ok_or_else(|| {
            anyhow!(
                "refusing to write {label} to path without a regular file name: {}",
                path.display()
            )
        })?;
        let dst_name = CString::new(dst_name_os.as_bytes()).map_err(|_| {
            anyhow!(
                "destination {label} file name contains NUL byte: {}",
                path.display()
            )
        })?;

        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        // [R12-NS-H2 + R13-H5 + R14-H3 + R15-M8 + R15-M9] Walk trusted ancestors from `/`,
        // creating any missing parent directory components ONLY AFTER validating their containing
        // directory (ownership, mode, mount, ACLs, and symlink ownership) and durably fsyncing
        // every containing parent directory as children are created, returning the pinned verified
        // parent `dirfd` through commit!
        let parent_dir_file =
            open_or_create_verified_parent_dir_no_acl(parent, label, true, false, true)?;
        let tmp_name_str = generate_staged_tmp_name(dst_name_os, label)?;
        stage_private_temp_file_in_pinned_dir(
            &parent_dir_file,
            parent,
            dst_name,
            tmp_name_str,
            data,
            label,
        )
    }
}

use fault_injection::{GenerationFault, ReadHooks};
#[cfg(test)]
use fault_injection::{
    read_direct_bundle_files, read_verified_generation_bundle_inner,
    read_verified_generation_bundle_with_hooks, read_verified_summary_receipt_inner,
};

/// [R7-N-M5] Opens `dir_path` for `fsync`, NEVER silently converting `PermissionDenied` or
/// `NotFound` into a skipped sync.
#[cfg(unix)]
fn open_dir_for_sync(dir_path: &Path, label: &str) -> Result<fs::File> {
    fs::File::open(dir_path).with_context(|| {
        format!(
            "failed to open directory {} before syncing {label}",
            dir_path.display()
        )
    })
}

/// [R8-NS-M4] Propagates ALL directory `fsync` errors (including `EINVAL`, `EROFS`, `ENOTSUP`,
/// `EOPNOTSUPP`, and `ErrorKind::Unsupported`) on durability-critical commit and rollback paths so
/// rollback NEVER discards its backup directory when durability was not established.
#[cfg(unix)]
fn check_dir_sync_result(res: io::Result<()>, dir_path: &Path, label: &str) -> Result<()> {
    res.with_context(|| format!("failed to fsync {label} at {}", dir_path.display()))
}

#[cfg(unix)]
fn sync_dir_file(dir: &fs::File, dir_path: &Path, label: &str) -> Result<()> {
    check_dir_sync_result(dir.sync_all(), dir_path, label)
}

fn sync_directory(dir_path: &Path, label: &str) -> Result<()> {
    #[cfg(unix)]
    {
        let dir = open_dir_for_sync(dir_path, label)?;
        sync_dir_file(&dir, dir_path, label)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (dir_path, label);
        Ok(())
    }
}

#[cfg(all(test, unix))]
static SUMMARY_DIR_CREATE_PARENT_FSYNCS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(all(test, unix))]
#[derive(Default)]
struct TestSummaryDirFsyncHook {
    fail_on_path: Option<PathBuf>,
    synced_paths: Vec<PathBuf>,
}

#[cfg(all(test, unix))]
thread_local! {
    static TEST_SUMMARY_DIR_FSYNC_HOOK: std::cell::RefCell<TestSummaryDirFsyncHook> =
        std::cell::RefCell::new(TestSummaryDirFsyncHook::default());
}

#[cfg(unix)]
fn fsync_durable_dir_fd(
    dir_fd: std::os::fd::RawFd,
    display_path: &Path,
    purpose: &str,
) -> Result<()> {
    #[cfg(test)]
    {
        let should_fail = TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.synced_paths.push(display_path.to_path_buf());
            h.fail_on_path
                .as_deref()
                .is_some_and(|p| p == display_path)
        });
        if should_fail {
            bail!(
                "injected fsync failure for {purpose} at {}",
                display_path.display()
            );
        }
    }
    // SAFETY: `dir_fd` is a valid open directory file descriptor.
    let rc = unsafe { libc::fsync(dir_fd) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        return Err(err)
            .with_context(|| format!("failed to fsync {purpose} at {}", display_path.display()));
    }
    Ok(())
}

/// Creates and verifies a durable directory, returning the same pinned descriptor
/// for callers that need to enforce stricter final ownership or permissions.
#[cfg(unix)]
pub fn open_private_dir_all_durable(dir: &Path) -> Result<fs::File> {
    if dir.as_os_str().is_empty() {
        bail!("private output directory path must not be empty");
    }
    open_or_create_verified_parent_dir_no_acl(dir, "private output directory", true, true, true)
}

/// [R9-NS-M5 + R15-M8 + R15-M9] Creates any missing directory components along `dir` step-by-step
/// with private `0o700` permissions on Unix via the root-anchored trusted descriptor walk:
/// - Validates every ancestor directory (ownership, mode, mount, and ACLs) and intermediate
///   symlink owner/enclosing directory BEFORE descending or creating any missing child directory.
/// - Establishes a containing-parent `fsync` barrier at every created AND existing component so
///   newly created ancestor entries survive power loss and retries never skip a failed barrier.
/// - Strictly refuses a symlink as the final target directory and verifies final directory trust.
pub fn create_dir_all_private_durable(dir: &Path) -> Result<()> {
    if dir.as_os_str().is_empty() {
        bail!("private output directory path must not be empty");
    }

    #[cfg(unix)]
    {
        open_private_dir_all_durable(dir)?;
        Ok(())
    }

    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create output directory {}", dir.display()))?;
        if !fs::metadata(dir)
            .with_context(|| format!("failed to stat output directory {}", dir.display()))?
            .is_dir()
        {
            bail!("output directory path is not a directory: {}", dir.display());
        }
        Ok(())
    }
}

/// [R7-N-H2 + R10-NS-M7] Acquires an exclusive blocking `flock(LOCK_EX)` on a private `0o600`
/// sidecar lock file (`O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC`) so concurrent writers to the
/// same bundle serialize cleanly and NEVER interleave generation publications or renames.
/// Requires `nlink() == 1` on the opened descriptor BEFORE `fchmod(0o600)` or `flock` so
/// publication can never mutate permissions of a hard-linked same-owner file.
/// [R12-NS-M3] Opened, validated, and exclusively locked bundle sidecar file along with its
/// verified `(dev, ino)` identity for deadlock-free inode-ordered acquisition and post-open
/// destination-alias re-verification.
#[cfg(unix)]
struct HeldBundleFlock {
    file: fs::File,
    path: PathBuf,
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
fn prevalidate_existing_bundle_lock_path(lock_path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;

    match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to acquire bundle flock on symlink: {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to acquire bundle flock on non-regular file: {}",
                    lock_path.display()
                );
            }
            if meta.nlink() != 1 {
                bail!(
                    "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
                    lock_path.display(),
                    meta.nlink()
                );
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err)
            .with_context(|| format!("failed to stat bundle lock file {}", lock_path.display())),
    }
}

/// [R10-NS-M7 + R12-NS-M3] Opens (or creates `0o600`) and validates a sidecar bundle lock file
/// WITHOUT calling `flock` yet:
/// - Verifies parent directory has no unsafe extended/POSIX ACL before `openat`.
/// - Verifies regular file (`S_IFREG`), single hard link (`nlink == 1`), owner `uid == euid`,
///   non-group/world-writable mode (`mode & 0o022 == 0`), and no unsafe extended/POSIX ACL BEFORE
///   enforcing `fchmod(0o600)`.
#[cfg(unix)]
fn open_and_validate_bundle_lock_fd(lock_path: &Path) -> Result<HeldBundleFlock> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    prevalidate_existing_bundle_lock_path(lock_path)?;

    let lock_name = lock_path.file_name().ok_or_else(|| {
        anyhow!(
            "bundle lock file path has no regular filename: {}",
            lock_path.display()
        )
    })?;
    let lock_parent = match lock_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let parent_dir = open_verified_parent_dir_no_acl(lock_parent, "bundle lock file")?;
    let c_name = CString::new(lock_name.as_bytes())
        .map_err(|_| anyhow!("bundle lock file name contains NUL byte: {}", lock_path.display()))?;

    // SAFETY: `parent_dir` is a verified open directory fd, `c_name` is NUL-terminated, and
    // variadic `mode` is promoted to `libc::c_uint`.
    let fd = unsafe {
        libc::openat(
            parent_dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to open private bundle lock file {}",
                lock_path.display()
            )
        });
    }
    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
    let lock_file = unsafe { fs::File::from_raw_fd(fd) };

    let meta = lock_file.metadata().with_context(|| {
        format!(
            "failed to fstat bundle lock file {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "bundle lock file is not a regular file: {}",
            lock_path.display()
        );
    }
    // [R10-NS-M7] Require single hard link (`nlink() == 1`) BEFORE `fchmod(0o600)` or `flock`.
    if meta.nlink() != 1 {
        bail!(
            "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            lock_path.display(),
            meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "bundle lock file at {} is owned by uid {} (expected euid {euid})",
            lock_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "bundle lock file at {} has group/world-writable mode {:04o}",
            lock_path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(lock_file.as_raw_fd(), lock_path, "bundle lock file", false)?;
    lock_file
        .set_permissions(fs::Permissions::from_mode(0o600))
        .with_context(|| {
            format!(
                "failed to fchmod 0600 bundle lock file {}",
                lock_path.display()
            )
        })?;

    Ok(HeldBundleFlock {
        file: lock_file,
        path: lock_path.to_path_buf(),
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

/// [R12-NS-M3] Re-verifies a locked sidecar file descriptor after `flock(LOCK_EX)`:
/// returns `Ok(true)` if the live pathname still names the exact same `nlink == 1` inode,
/// `Ok(false)` if the pathname was unlinked or replaced while waiting for `flock`, or `Err` on
/// security invariant violations (symlink, foreign owner, hard link, writable mode, unsafe ACL).
#[cfg(unix)]
fn verify_held_bundle_flock_identity(held: &HeldBundleFlock) -> Result<bool> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::MetadataExt as _;

    let fd_meta = held.file.metadata().with_context(|| {
        format!(
            "failed to fstat held bundle lock file {}",
            held.path.display()
        )
    })?;
    if !fd_meta.file_type().is_file() {
        bail!(
            "held bundle lock file is not a regular file: {}",
            held.path.display()
        );
    }
    if fd_meta.nlink() == 0 {
        return Ok(false);
    }
    if fd_meta.nlink() != 1 {
        bail!(
            "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            held.path.display(),
            fd_meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if fd_meta.uid() != euid {
        bail!(
            "bundle lock file at {} is owned by uid {} (expected euid {euid})",
            held.path.display(),
            fd_meta.uid()
        );
    }
    let mode = fd_meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "bundle lock file at {} has group/world-writable mode {:04o}",
            held.path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(
        held.file.as_raw_fd(),
        &held.path,
        "held bundle lock file",
        false,
    )?;
    if fd_meta.dev() != held.dev || fd_meta.ino() != held.ino {
        return Ok(false);
    }

    match fs::symlink_metadata(&held.path) {
        Ok(pmeta) => {
            if pmeta.file_type().is_symlink() {
                bail!(
                    "refusing bundle lock replaced with symlink: {}",
                    held.path.display()
                );
            }
            if !pmeta.file_type().is_file() {
                bail!(
                    "refusing bundle lock replaced with non-regular file: {}",
                    held.path.display()
                );
            }
            if pmeta.nlink() != 1 {
                bail!(
                    "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
                    held.path.display(),
                    pmeta.nlink()
                );
            }
            Ok(pmeta.dev() == held.dev && pmeta.ino() == held.ino)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err).with_context(|| {
            format!(
                "failed to stat bundle lock file {} after flock",
                held.path.display()
            )
        }),
    }
}

/// [R11-NS-M7 + R12-NS-M3] Opens and validates ALL requested sidecar lockfiles FIRST (before
/// acquiring any `flock`), sorts and deduplicates them by actual opened `(st_dev, st_ino)` (so
/// initially-absent APFS Unicode normalization-equivalent lock names NEVER self-block), acquires
/// `flock(LOCK_EX)` strictly in ascending `(st_dev, st_ino)` order, and re-verifies each locked
/// inode's identity & `nlink == 1` against the live directory entry.
#[cfg(unix)]
fn acquire_bundle_flocks_ordered(lock_paths: &[&Path]) -> Result<Vec<HeldBundleFlock>> {
    use std::os::fd::AsRawFd as _;

    for _attempt in 0..3usize {
        // Pre-validate every existing lockfile BEFORE creating or opening any sibling lockfile.
        for &lp in lock_paths {
            prevalidate_existing_bundle_lock_path(lp)?;
        }

        // Phase 1: Open & validate ALL requested sidecars BEFORE locking any of them.
        let mut opened: Vec<HeldBundleFlock> = Vec::with_capacity(lock_paths.len());
        for &lp in lock_paths {
            opened.push(open_and_validate_bundle_lock_fd(lp)?);
        }

        // Phase 2: Sort and deduplicate by actual opened `(st_dev, st_ino)` so normalization-
        // equivalent APFS lock paths collapse to ONE descriptor before any `flock` call.
        opened.sort_by_key(|h| (h.dev, h.ino));
        opened.dedup_by(|a, b| a.dev == b.dev && a.ino == b.ino);

        // Phase 3: Acquire `flock(LOCK_EX)` strictly in ascending `(st_dev, st_ino)` order.
        for held in &opened {
            loop {
                // SAFETY: `held.file.as_raw_fd()` is a valid open file descriptor owned by `held`.
                let rc = unsafe { libc::flock(held.file.as_raw_fd(), libc::LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err).with_context(|| {
                    format!(
                        "failed to acquire exclusive flock on bundle lock file {}",
                        held.path.display()
                    )
                });
            }
        }

        // Phase 4: Re-verify `(dev, ino)` and `nlink == 1` for every held lock; retry cleanly if
        // a lock pathname was replaced while waiting.
        let mut all_valid = true;
        for held in &opened {
            if !verify_held_bundle_flock_identity(held)? {
                all_valid = false;
                break;
            }
        }
        if all_valid {
            return Ok(opened);
        }
        drop(opened);
    }

    bail!("bundle sidecar lock files changed identity repeatedly while acquiring ordered locks")
}

#[cfg(unix)]
fn acquire_bundle_flock(lock_path: &Path) -> Result<HeldBundleFlock> {
    let mut held = acquire_bundle_flocks_ordered(&[lock_path])?;
    held.pop()
        .ok_or_else(|| anyhow!("missing acquired bundle lock for {}", lock_path.display()))
}

/// [R12-NS-M3] Post-open alias re-verification confirming that NO publication destination or
/// cross-purpose sidecar aliases ANY currently held lock inode `(st_dev, st_ino)` (defeating
/// initially-absent APFS Unicode NFC/NFD normalization aliases that pass pre-open checks).
#[cfg(unix)]
fn ensure_paths_do_not_alias_held_locks(
    targets: &[(&Path, &str)],
    held_locks: &[HeldBundleFlock],
) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;

    for &(target, label) in targets {
        for held in held_locks {
            if paths_refer_to_same_target(target, &held.path)? {
                bail!(
                    "{label} path {} collides with active bundle lock sidecar path {}",
                    target.display(),
                    held.path.display()
                );
            }
            if let Ok(lmeta) = fs::symlink_metadata(target)
                && lmeta.dev() == held.dev
                && lmeta.ino() == held.ino
            {
                bail!(
                    "{label} path {} aliases active bundle lock inode ({}, {}) at {}",
                    target.display(),
                    held.dev,
                    held.ino,
                    held.path.display()
                );
            }
            if let Ok(meta) = fs::metadata(target)
                && meta.dev() == held.dev
                && meta.ino() == held.ino
            {
                bail!(
                    "{label} path {} resolves to active bundle lock inode ({}, {}) at {}",
                    target.display(),
                    held.dev,
                    held.ino,
                    held.path.display()
                );
            }
        }
    }
    Ok(())
}

/// [R12-NS-M3] Verifies that NO destination in `targets` aliases the live inode of a freshly
/// published internal sidecar (`manifest` or `.tx.json`).
#[cfg(unix)]
fn ensure_targets_do_not_alias_existing_sidecar(
    targets: &[(&Path, &[u8], &str)],
    sidecar_path: &Path,
    sidecar_label: &str,
) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;

    let smeta = fs::symlink_metadata(sidecar_path).with_context(|| {
        format!(
            "failed to stat published {sidecar_label} at {} for alias check",
            sidecar_path.display()
        )
    })?;
    let (sdev, sino) = (smeta.dev(), smeta.ino());
    for &(target, _, target_label) in targets {
        if let Ok(tmeta) = fs::symlink_metadata(target)
            && tmeta.dev() == sdev
            && tmeta.ino() == sino
        {
            bail!(
                "{target_label} path {} aliases published {sidecar_label} inode ({sdev}, {sino}) at {}",
                target.display(),
                sidecar_path.display()
            );
        }
    }
    Ok(())
}

/// [R8-NS-M3 + R10-NS-M7] Acquires a shared blocking `flock(LOCK_SH)` on the private `0o600`
/// sidecar lock file (`O_NOFOLLOW | O_CLOEXEC`) so readers pin the current generation while
/// verifying and reading all three files from their open descriptors, preventing any concurrent
/// publisher from deleting that generation mid-read.
///
/// When `create_if_missing` is `false`, returns `Ok(None)` without creating a lock file if it does
/// not exist yet (preserving clean standalone/non-manifest reads). When `create_if_missing` is
/// `true`, tries read-only open first (so read-only directories with an existing lock file still
/// lock cleanly) and falls back to `O_CREAT` (`0o600`), degrading to `Ok(None)` ONLY on `EROFS`.
#[cfg(unix)]
fn acquire_bundle_flock_shared(
    lock_path: &Path,
    create_if_missing: bool,
) -> Result<Option<fs::File>> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to acquire shared bundle flock on symlink: {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to acquire shared bundle flock on non-regular file: {}",
                    lock_path.display()
                );
            }
            if meta.nlink() != 1 {
                bail!(
                    "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
                    lock_path.display(),
                    meta.nlink()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if !create_if_missing {
                return Ok(None);
            }
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to stat bundle lock file {}", lock_path.display()));
        }
    }

    let c_path = CString::new(lock_path.as_os_str().as_bytes())
        .map_err(|_| anyhow!("bundle lock file path contains NUL byte: {}", lock_path.display()))?;

    // [R15-L3] Open with `O_NONBLOCK` so a concurrent replacement with a FIFO cannot hang a
    // receipt reader before `fstat` verifies the opened descriptor is a regular file.
    let mut opened_rw = false;
    // SAFETY: `c_path` is a valid NUL-terminated path.
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    let fd = if fd >= 0 {
        fd
    } else {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            if !create_if_missing {
                return Ok(None);
            }
            opened_rw = true;
            // SAFETY: `c_path` is a valid NUL-terminated path and `mode` is promoted to `libc::c_uint`.
            let cfd = unsafe {
                libc::open(
                    c_path.as_ptr(),
                    libc::O_RDWR
                        | libc::O_CREAT
                        | libc::O_NOFOLLOW
                        | libc::O_NONBLOCK
                        | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if cfd < 0 {
                let cerr = io::Error::last_os_error();
                if cerr.raw_os_error() == Some(libc::EROFS) {
                    return Ok(None);
                }
                return Err(cerr).with_context(|| {
                    format!(
                        "failed to open private bundle lock file {}",
                        lock_path.display()
                    )
                });
            }
            cfd
        } else {
            return Err(err).with_context(|| {
                format!(
                    "failed to open private bundle lock file {}",
                    lock_path.display()
                )
            });
        }
    };
    // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
    let lock_file = unsafe { fs::File::from_raw_fd(fd) };

    let meta = lock_file.metadata().with_context(|| {
        format!(
            "failed to fstat bundle lock file {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "bundle lock file is not a regular file: {}",
            lock_path.display()
        );
    }
    if meta.nlink() != 1 {
        bail!(
            "bundle lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            lock_path.display(),
            meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "bundle lock file at {} is owned by uid {} (expected euid {euid})",
            lock_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "bundle lock file at {} has group/world-writable mode {:04o}",
            lock_path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(lock_file.as_raw_fd(), lock_path, "bundle lock file", false)?;
    if opened_rw && mode != 0o600 {
        lock_file
            .set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| {
                format!(
                    "failed to fchmod 0600 bundle lock file {}",
                    lock_path.display()
                )
            })?;
    }

    loop {
        // SAFETY: `lock_file.as_raw_fd()` is a valid open file descriptor owned by `lock_file`.
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_SH) };
        if rc == 0 {
            break;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err).with_context(|| {
            format!(
                "failed to acquire shared flock on bundle lock file {}",
                lock_path.display()
            )
        });
    }

    Ok(Some(lock_file))
}

/// [R10-NS-M10] Portable exclusive blocking file lock (`std::fs::File::lock`) for non-Unix
/// platforms (and directly unit-tested on Unix), refusing symlinks and non-regular files.
#[cfg(any(not(unix), test))]
fn acquire_bundle_std_lock_exclusive(lock_path: &Path) -> Result<fs::File> {
    match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to acquire bundle lock on symlink: {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to acquire bundle lock on non-regular file: {}",
                    lock_path.display()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to stat bundle lock file {}", lock_path.display()));
        }
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let lock_file = opts.open(lock_path).with_context(|| {
        format!(
            "failed to open private bundle lock file {}",
            lock_path.display()
        )
    })?;
    let meta = lock_file.metadata().with_context(|| {
        format!(
            "failed to stat bundle lock file {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "bundle lock file is not a regular file: {}",
            lock_path.display()
        );
    }
    loop {
        match lock_file.lock() {
            Ok(()) => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to acquire exclusive lock on bundle lock file {}",
                        lock_path.display()
                    )
                });
            }
        }
    }
    Ok(lock_file)
}

/// [R10-NS-M10] Portable shared blocking file lock (`std::fs::File::lock_shared`) for non-Unix
/// platforms (and directly unit-tested on Unix), refusing symlinks and non-regular files.
#[cfg(any(not(unix), test))]
fn acquire_bundle_std_lock_shared(
    lock_path: &Path,
    create_if_missing: bool,
) -> Result<Option<fs::File>> {
    match fs::symlink_metadata(lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to acquire shared bundle lock on symlink: {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to acquire shared bundle lock on non-regular file: {}",
                    lock_path.display()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if !create_if_missing {
                return Ok(None);
            }
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to stat bundle lock file {}", lock_path.display()));
        }
    }

    let mut read_opts = fs::OpenOptions::new();
    read_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        read_opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }

    let lock_file = match read_opts.open(lock_path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if !create_if_missing {
                return Ok(None);
            }
            let mut create_opts = fs::OpenOptions::new();
            create_opts.read(true).write(true).create(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                create_opts
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
            }
            match create_opts.open(lock_path) {
                Ok(file) => file,
                Err(cerr) if cerr.kind() == io::ErrorKind::ReadOnlyFilesystem => return Ok(None),
                Err(cerr) => {
                    return Err(cerr).with_context(|| {
                        format!(
                            "failed to open private bundle lock file {}",
                            lock_path.display()
                        )
                    });
                }
            }
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to open private bundle lock file {}",
                    lock_path.display()
                )
            });
        }
    };

    let meta = lock_file.metadata().with_context(|| {
        format!(
            "failed to stat bundle lock file {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "bundle lock file is not a regular file: {}",
            lock_path.display()
        );
    }

    loop {
        match lock_file.lock_shared() {
            Ok(()) => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to acquire shared lock on bundle lock file {}",
                        lock_path.display()
                    )
                });
            }
        }
    }

    Ok(Some(lock_file))
}

#[cfg(not(unix))]
fn acquire_bundle_flock(lock_path: &Path) -> Result<fs::File> {
    acquire_bundle_std_lock_exclusive(lock_path)
}

#[cfg(not(unix))]
fn acquire_bundle_flock_shared(
    lock_path: &Path,
    create_if_missing: bool,
) -> Result<Option<fs::File>> {
    acquire_bundle_std_lock_shared(lock_path, create_if_missing)
}

fn default_bundle_gen_manifest_version() -> u32 {
    BUNDLE_GEN_MANIFEST_VERSION
}

/// Atomic single-pointer manifest written to `.<stem>.gen.json` beside `summary_path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct BundleGenerationManifest {
    #[serde(default = "default_bundle_gen_manifest_version")]
    version: u32,
    generation_dir: String,
    summary_sha384: String,
    enc_sha384: String,
    key_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary_file_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    enc_file_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    key_file_name: Option<String>,
}

#[cfg_attr(not(any(target_os = "macos", target_os = "windows", test)), allow(dead_code))]
fn strip_suffix_ascii_case_insensitive<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let suffix_len = suffix.len();
    if s.len() >= suffix_len {
        let split = s.len() - suffix_len;
        if s.is_char_boundary(split) && s[split..].eq_ignore_ascii_case(suffix) {
            return Some(&s[..split]);
        }
    }
    None
}

/// [R10-NS-M6 + R12-NS-M9 + R12-NS-M10] Resolves the actual on-disk directory-entry basename for
/// an existing non-symlink `path` without dereferencing a final symlink, handling BOTH:
/// - case-aliased spellings on confirmed case-insensitive volumes (e.g. `run.JSON` -> `run.json`,
///   `SUMMARY.RECEIPT.JSON` -> `summary.receipt.json`), AND
/// - Unicode normalization-equivalent spellings (NFC vs NFD, e.g. `cafe\u{0301}.json` ->
///   `caf\u{00e9}.json`) on BOTH case-insensitive AND case-sensitive APFS volumes!
///
/// When `case_sensitive` is `true`, refuses to fold purely ASCII case differences so distinct
/// ASCII spellings (`sample.json` vs `sample.JSON`) never collapse.
fn resolve_actual_entry_basename_with_case(
    path: &Path,
    requested_name: &str,
    case_sensitive: bool,
) -> Option<String> {
    resolve_actual_entry_basename_inner(path, requested_name, case_sensitive, cfg!(target_os = "macos"))
}

fn resolve_actual_entry_basename_inner(
    path: &Path,
    requested_name: &str,
    case_sensitive: bool,
    #[cfg_attr(not(unix), allow(unused_variables))] allow_canonicalize_fast_path: bool,
) -> Option<String> {
    let lmeta = fs::symlink_metadata(path).ok()?;
    if lmeta.file_type().is_symlink() {
        return None;
    }

    let allow_different_spelling = |actual: &str| -> bool {
        if actual == requested_name {
            return true;
        }
        if case_sensitive {
            // On case-sensitive volumes (e.g. case-sensitive APFS), pure-ASCII names differing
            // only in bytes/case can NEVER be the same directory entry, whereas non-ASCII Unicode
            // normalization forms (NFC vs NFD) CAN name the exact same APFS catalog entry.
            !(actual.is_ascii() && requested_name.is_ascii())
        } else {
            true
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let target_dev = lmeta.dev();
        let target_ino = lmeta.ino();

        // [R14-L1] Fast path ONLY on macOS where Darwin's `fs::canonicalize` (`F_GETPATH`) returns
        // the true APFS/HFS+ catalog entry spelling in O(1) when `nlink == 1`. On Linux (including
        // glibc `realpath` on casefolded ext4/f2fs directories), `canonicalize` echoes the caller's
        // spelling, so we MUST use the authoritative `read_dir(parent)` inode lookup below!
        if allow_canonicalize_fast_path
            && lmeta.nlink() == 1
            && let Ok(canon) = fs::canonicalize(path)
            && let Some(canon_name) = canon.file_name().and_then(|n| n.to_str())
            && allow_different_spelling(canon_name)
            && let Ok(cmeta) = fs::symlink_metadata(&canon)
            && !cmeta.file_type().is_symlink()
            && cmeta.dev() == target_dev
            && cmeta.ino() == target_ino
        {
            return Some(canon_name.to_string());
        }

        // Authoritative parent `read_dir` inode match (handles casefolded Linux ext4/f2fs
        // directories, `nlink > 1` such as a live backup hard link in a child directory, and any
        // filesystem where `realpath` echoes the caller's spelling).
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(entries) = fs::read_dir(parent) {
            let mut inode_matches: Vec<String> = Vec::new();
            for entry in entries.flatten() {
                let ename_os = entry.file_name();
                let Some(ename) = ename_os.to_str() else {
                    continue;
                };
                if let Ok(emeta) = fs::symlink_metadata(entry.path())
                    && !emeta.file_type().is_symlink()
                    && emeta.dev() == target_dev
                    && emeta.ino() == target_ino
                {
                    if ename == requested_name {
                        return Some(ename.to_string());
                    }
                    inode_matches.push(ename.to_string());
                }
            }
            // Only return a single unambiguous directory-entry spelling in `parent` (if multiple
            // distinct hard-link entries coexist in `parent`, do NOT conflate them!).
            if inode_matches.len() == 1 && allow_different_spelling(&inode_matches[0]) {
                return Some(inode_matches.remove(0));
            }
            // On case-insensitive/casefolded directories with multiple hard links to the same
            // inode in `parent`, disambiguate via unique ASCII case-insensitive match.
            if !case_sensitive {
                let mut ci_matches: Vec<String> = inode_matches
                    .into_iter()
                    .filter(|ename| ename.eq_ignore_ascii_case(requested_name))
                    .collect();
                if ci_matches.len() == 1 {
                    return Some(ci_matches.remove(0));
                }
            }
        }

        Some(requested_name.to_string())
    }

    #[cfg(not(unix))]
    {
        if let Ok(canon) = fs::canonicalize(path)
            && let Some(canon_name) = canon.file_name().and_then(|n| n.to_str())
            && allow_different_spelling(canon_name)
            && (canon_name == requested_name || (!case_sensitive && canon_name.eq_ignore_ascii_case(requested_name)))
        {
            return Some(canon_name.to_string());
        }
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(entries) = fs::read_dir(parent) {
            let mut ci_match: Option<String> = None;
            for entry in entries.flatten() {
                let ename_os = entry.file_name();
                let Some(ename) = ename_os.to_str() else {
                    continue;
                };
                if ename == requested_name {
                    return Some(ename.to_string());
                }
                if !case_sensitive && ci_match.is_none() && ename.eq_ignore_ascii_case(requested_name)
                {
                    ci_match = Some(ename.to_string());
                }
            }
            if let Some(found) = ci_match {
                return Some(found);
            }
        }
        Some(requested_name.to_string())
    }
}

fn strip_summary_manifest_suffix(file_name: &str, case_sensitive: bool) -> &str {
    if !case_sensitive {
        strip_suffix_ascii_case_insensitive(file_name, ".summary.receipt.json")
            .or_else(|| strip_suffix_ascii_case_insensitive(file_name, ".json"))
            .unwrap_or(file_name)
    } else {
        file_name
            .strip_suffix(".summary.receipt.json")
            .or_else(|| file_name.strip_suffix(".json"))
            .unwrap_or(file_name)
    }
}

fn is_valid_manifest_stem(stem: &str) -> bool {
    !stem.is_empty()
        && stem != "."
        && stem != ".."
        && !stem.contains('/')
        && !stem.contains('\\')
        && !stem.contains('\0')
}

/// [R10-NS-M6 + R11-NS-M5 + R12-NS-M9] Derives the bundle manifest stem for `summary_path`.
/// Uses the actual volume case-sensitivity of `summary_path`'s parent directory
/// (`fpathconf(_PC_CASE_SENSITIVE)` on macOS):
/// - On confirmed case-insensitive volumes, strips `.summary.receipt.json` and `.json`
///   case-insensitively and resolves the actual on-disk directory-entry basename so case-aliased
///   and Unicode-normalized paths derive identical sidecars.
/// - On case-sensitive volumes (including case-sensitive APFS and Linux), preserves exact ASCII
///   casing so `sample.json` and `sample.JSON` remain distinct, while STILL resolving non-ASCII
///   APFS Unicode normalization forms (NFC vs NFD) to the actual on-disk directory entry!
fn bundle_manifest_stem(summary_path: &Path) -> Result<String> {
    let summary_dir = match summary_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let case_sensitive = dir_is_case_sensitive(summary_dir);

    let raw_file_name = summary_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow!(
                "summary receipt path {} does not have a valid UTF-8 file name",
                summary_path.display()
            )
        })?;

    let should_resolve_actual = !case_sensitive || !raw_file_name.is_ascii();
    let resolved_name = if should_resolve_actual {
        resolve_actual_entry_basename_with_case(summary_path, raw_file_name, case_sensitive)
    } else {
        None
    };
    let file_name = resolved_name.as_deref().unwrap_or(raw_file_name);

    let initial_stem = strip_summary_manifest_suffix(file_name, case_sensitive);
    if !is_valid_manifest_stem(initial_stem) {
        bail!(
            "invalid summary receipt file name {:?} for bundle manifest stem",
            file_name
        );
    }

    if should_resolve_actual && resolved_name.is_none() {
        let candidate_manifest_name = format!(".{initial_stem}.gen.json");
        let candidate_manifest_path = summary_dir.join(&candidate_manifest_name);
        if let Some(actual_manifest_name) = resolve_actual_entry_basename_with_case(
            &candidate_manifest_path,
            &candidate_manifest_name,
            case_sensitive,
        ) && let Some(inner) = actual_manifest_name.strip_prefix('.')
            && let Some(actual_stem) = if case_sensitive {
                inner.strip_suffix(".gen.json")
            } else {
                strip_suffix_ascii_case_insensitive(inner, ".gen.json")
            }
            && is_valid_manifest_stem(actual_stem)
        {
            return Ok(actual_stem.to_string());
        }
    }

    Ok(initial_stem.to_string())
}

fn bundle_stem_and_sidecar_paths(summary_path: &Path) -> Result<(String, PathBuf, PathBuf)> {
    let summary_dir = match summary_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = bundle_manifest_stem(summary_path)?;
    Ok((
        stem.clone(),
        summary_dir.join(format!(".{stem}.gen.json")),
        summary_dir.join(format!(".{stem}.gen.lock")),
    ))
}

fn standalone_audit_parent_and_name(enc_path: &Path) -> Result<(&Path, String)> {
    let parent = match enc_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let raw_enc_name = enc_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow!(
                "encrypted audit archive path {} does not have a valid UTF-8 file name",
                enc_path.display()
            )
        })?;
    if !is_valid_manifest_stem(raw_enc_name) {
        bail!(
            "invalid encrypted audit archive file name {:?} for sidecar derivation",
            raw_enc_name
        );
    }

    let case_sensitive = dir_is_case_sensitive(parent);
    let should_resolve_actual =
        !case_sensitive || (cfg!(target_os = "macos") && !raw_enc_name.is_ascii());
    if should_resolve_actual {
        if let Some(resolved) =
            resolve_actual_entry_basename_with_case(enc_path, raw_enc_name, case_sensitive)
        {
            return Ok((parent, resolved));
        }
        let candidate_lock_name = format!(".{raw_enc_name}.lock");
        let candidate_lock_path = parent.join(&candidate_lock_name);
        if let Some(actual_lock_name) = resolve_actual_entry_basename_with_case(
            &candidate_lock_path,
            &candidate_lock_name,
            case_sensitive,
        ) && let Some(inner) = actual_lock_name.strip_prefix('.')
            && let Some(actual_name) = if case_sensitive {
                inner.strip_suffix(".lock")
            } else {
                strip_suffix_ascii_case_insensitive(inner, ".lock")
            }
            && is_valid_manifest_stem(actual_name)
        {
            return Ok((parent, actual_name.to_string()));
        }
    }

    Ok((parent, raw_enc_name.to_string()))
}

/// [R10-NS-M8 + R11-NS-M7] Shared standalone audit writer lock sidecar path (`.{enc_name}.lock`)
/// used by [`write_encrypted_audit_files`] (exclusive lock),
/// [`persist_summary_and_audit_bundle_atomic`] (ordered exclusive lock), direct bundle readers
/// (shared lock), and CLI output-collision guards.
pub fn standalone_audit_lock_path(enc_path: &Path) -> Result<PathBuf> {
    let (parent, enc_name) = standalone_audit_parent_and_name(enc_path)?;
    Ok(parent.join(format!(".{enc_name}.lock")))
}

/// [R11-NS-M8] Durable standalone audit rotation transaction marker sidecar path
/// (`.{enc_name}.tx.json`) written under exclusive `.{enc_name}.lock` before rotating
/// `(enc_path, key_path)` and removed after both files and parent directories are durably synced.
pub fn standalone_audit_tx_path(enc_path: &Path) -> Result<PathBuf> {
    let (parent, enc_name) = standalone_audit_parent_and_name(enc_path)?;
    Ok(parent.join(format!(".{enc_name}.tx.json")))
}

fn is_valid_pid_nonce_suffix_with_case(rest: &str, case_sensitive: bool) -> bool {
    let Some((pid_str, nonce_hex)) = rest.split_once('-') else {
        return false;
    };
    if pid_str.is_empty() || !pid_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(pid) = pid_str.parse::<u32>() else {
        return false;
    };
    if pid.to_string() != pid_str {
        return false;
    }
    nonce_hex.len() == 32
        && nonce_hex.bytes().all(|b| {
            if case_sensitive {
                matches!(b, b'0'..=b'9' | b'a'..=b'f')
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

fn is_valid_pid_nonce_suffix(rest: &str) -> bool {
    is_valid_pid_nonce_suffix_with_case(rest, true)
}

fn extract_any_gen_dir_stem(name: &str, case_sensitive: bool) -> Option<String> {
    let after_dot = name.strip_prefix('.')?;
    let (stem, rest) = if case_sensitive {
        after_dot.rsplit_once(".gen-")?
    } else {
        let lower = after_dot.to_ascii_lowercase();
        let idx = lower.rfind(".gen-")?;
        if !after_dot.is_char_boundary(idx) || !after_dot.is_char_boundary(idx + 5) {
            return None;
        }
        (&after_dot[..idx], &after_dot[(idx + 5)..])
    };
    if !is_valid_manifest_stem(stem) || !is_valid_pid_nonce_suffix_with_case(rest, case_sensitive) {
        return None;
    }
    let mut comps = Path::new(name).components();
    if !(matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()) {
        return None;
    }
    Some(stem.to_string())
}

fn is_any_gen_dir_name(name: &str) -> bool {
    extract_any_gen_dir_stem(name, true).is_some()
}

fn is_valid_backup_dir_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(".conn-backup-") else {
        return false;
    };
    if !is_valid_pid_nonce_suffix(rest) {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// [R14-M8] Shared platform-aware single-component basename validator used identically by bundle
/// manifest publication AND [`collect_bundle_protected_paths`] so every published compatibility
/// target filename (including valid Unix basenames containing `\`) is protected against overwrite.
fn is_safe_manifest_entry_basename(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\0') {
        return false;
    }
    #[cfg(not(unix))]
    if name.contains('\\') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_safe_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && {
            let mut comps = Path::new(name).components();
            matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
        }
}

fn is_valid_staged_tmp_name(name: &str) -> bool {
    if !is_safe_single_filename(name) || !name.starts_with('.') {
        return false;
    }
    let Some((prefix, rest)) = name.rsplit_once(".tmp-") else {
        return false;
    };
    prefix.len() > 1 && is_valid_pid_nonce_suffix(rest)
}

fn is_valid_restore_tmp_name(name: &str) -> bool {
    if !is_safe_single_filename(name) || !name.starts_with('.') {
        return false;
    }
    let Some((prefix, rest)) = name.rsplit_once(".restore-") else {
        return false;
    };
    prefix.len() > 1 && is_valid_pid_nonce_suffix(rest)
}

fn is_valid_any_gen_dir_name(name: &str) -> bool {
    if !is_safe_single_filename(name) || !name.starts_with('.') {
        return false;
    }
    let Some((prefix, rest)) = name.rsplit_once(".gen-") else {
        return false;
    };
    prefix.len() > 1 && is_valid_pid_nonce_suffix(rest)
}

/// [R15-M6] Durably removes ONLY the three known generation artifact files inside `gen_dir_name`
/// (anchored strictly to pinned `parent_file`) followed by `unlinkat(AT_REMOVEDIR)` and
/// `sync_dir_file(parent_file)`, propagating unexpected I/O errors so recovery records are
/// retained until plaintext key deletion is durable!
#[cfg(unix)]
fn remove_known_gen_dir_in_pinned_parent_durable(
    parent_file: &fs::File,
    parent_path: &Path,
    gen_dir_name: &str,
    sync_label: &str,
) -> Result<()> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    let c_gname = CString::new(gen_dir_name)
        .map_err(|_| anyhow!("generation directory name contains NUL byte: {gen_dir_name:?}"))?;
    let gen_display = parent_path.join(gen_dir_name);
    // SAFETY: `parent_file` is an open verified directory fd and `c_gname` is NUL-terminated.
    let dir_fd = unsafe {
        libc::openat(
            parent_file.as_raw_fd(),
            c_gname.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir_fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(());
        }
        return Err(err).with_context(|| {
            format!(
                "failed to open generation directory {} for durable cleanup",
                gen_display.display()
            )
        });
    }
    // SAFETY: `dir_fd` was returned by `libc::openat` and is exclusively owned here.
    let dir_file = unsafe { fs::File::from_raw_fd(dir_fd) };
    let meta = dir_file.metadata().with_context(|| {
        format!(
            "failed to fstat generation directory {} for durable cleanup",
            gen_display.display()
        )
    })?;
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if !meta.file_type().is_dir() || meta.uid() != euid || (meta.mode() & 0o077) != 0 {
        bail!(
            "refusing to clean up untrusted generation directory {} (uid={}, euid={euid}, mode={:04o})",
            gen_display.display(),
            meta.uid(),
            meta.mode() & 0o777
        );
    }
    verify_no_unsafe_acl_on_fd(
        dir_file.as_raw_fd(),
        &gen_display,
        "generation directory",
        true,
    )?;

    for name in [GEN_SUMMARY_FILENAME, GEN_ENC_FILENAME, GEN_KEY_FILENAME] {
        let c_name = CString::new(name).expect("static artifact name has no NUL");
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                dir_file.as_raw_fd(),
                c_name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                continue;
            }
            return Err(err).with_context(|| {
                format!(
                    "failed to fstatat {name} inside generation directory {} during cleanup",
                    gen_display.display()
                )
            });
        }
        if (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
            let urc = unsafe { libc::unlinkat(dir_file.as_raw_fd(), c_name.as_ptr(), 0) };
            if urc != 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::ENOENT) {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to unlink {name} inside generation directory {} during cleanup",
                            gen_display.display()
                        )
                    });
                }
            }
        }
    }

    let rm_rc = unsafe {
        libc::unlinkat(
            parent_file.as_raw_fd(),
            c_gname.as_ptr(),
            libc::AT_REMOVEDIR,
        )
    };
    if rm_rc != 0 {
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::ENOENT) => {}
            Some(libc::ENOTEMPTY | libc::EEXIST) => {
                // Unexpected non-artifact user files survive per R8-NS-M5, but durably sync the
                // unlinks of the three known artifact files (including plaintext `audit.key`)!
                sync_dir_file(&dir_file, &gen_display, "generation directory after artifact unlink")?;
            }
            _ => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to remove generation directory {} during cleanup",
                        gen_display.display()
                    )
                });
            }
        }
    }
    drop(dir_file);
    sync_dir_file(parent_file, parent_path, sync_label)?;
    Ok(())
}

/// [R8-NS-M5 + R9-NS-L3] Strictly validates the exact generated directory name format
/// `.<stem>.gen-<canonical_u32_pid>-<32_lowercase_hex>` produced by
/// [`create_private_immutable_gen_dir`] so a stale or corrupt manifest can NEVER match an
/// arbitrary prefix-sharing sibling directory or non-canonical leading-zero PID directory.
fn is_valid_gen_dir_name(name: &str, stem: &str) -> bool {
    let expected_prefix = format!(".{stem}.gen-");
    let Some(rest) = name.strip_prefix(&expected_prefix) else {
        return false;
    };
    if !is_valid_pid_nonce_suffix(rest) {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}


/// [R11-NS-L11 + R12-NS-H3] Descriptor-anchored RAII guard installed immediately after `mkdirat`
/// so any subsequent `openat`, `fchmod`, or ACL-verification failure removes ONLY the empty newly
/// created directory relative to the verified `parent_dir` fd via `unlinkat(..., AT_REMOVEDIR)`.
#[cfg(unix)]
struct DirAtCleanupGuard<'a> {
    parent_dir: &'a fs::File,
    child_name: CString,
    armed: bool,
}

#[cfg(unix)]
impl<'a> DirAtCleanupGuard<'a> {
    fn new(parent_dir: &'a fs::File, child_name: CString) -> Self {
        Self {
            parent_dir,
            child_name,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

#[cfg(unix)]
impl Drop for DirAtCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            use std::os::fd::AsRawFd as _;
            // SAFETY: `self.parent_dir` is a valid open directory fd outliving this guard and
            // `self.child_name` is NUL-terminated. `AT_REMOVEDIR` only removes an empty directory.
            unsafe {
                libc::unlinkat(
                    self.parent_dir.as_raw_fd(),
                    self.child_name.as_ptr(),
                    libc::AT_REMOVEDIR,
                );
            }
        }
    }
}

/// [R12-NS-H3] Creates a private `0o700` child directory strictly through directory descriptors:
/// 1. Opens and verifies `parent_dir` carries NO unsafe extended/POSIX ACL (`open_verified_parent_dir_no_acl`).
/// 2. Creates `dir_name` via `mkdirat(parent_fd, child_name, 0o700)` and arms `DirAtCleanupGuard`.
/// 3. Immediately opens the child via `openat(parent_fd, child_name, O_RDONLY | O_DIRECTORY |
///    O_NOFOLLOW | O_CLOEXEC)` and verifies `fstat` (`is_dir` and `uid == euid`).
/// 4. Applies `0o700` permissions (`fchmod`) and strips/verifies zero unsafe ACLs directly on the
///    verified child descriptor — NEVER calling path-based `fs::set_permissions`.
#[cfg(unix)]
fn create_private_subdir_in_pinned_dir_with_hook<F>(
    parent_file: &fs::File,
    parent_dir: &Path,
    dir_name: &str,
    label: &str,
    set_perms_fn: F,
) -> Result<(fs::File, PathBuf)>
where
    F: FnOnce(&fs::File) -> io::Result<()>,
{
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    let c_name = CString::new(dir_name)
        .map_err(|_| anyhow!("{label} name contains NUL byte: {:?}", dir_name))?;
    let dir_path = parent_dir.join(dir_name);

    // SAFETY: `parent_file` is a verified open directory fd and `c_name` is NUL-terminated.
    let mk_rc = unsafe { libc::mkdirat(parent_file.as_raw_fd(), c_name.as_ptr(), 0o700) };
    if mk_rc != 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to create private 0o700 {label} {}",
                dir_path.display()
            )
        });
    }
    // [R11-NS-L11 + R12-NS-H3] Arm descriptor-anchored cleanup guard IMMEDIATELY after mkdirat.
    let mut cleanup = DirAtCleanupGuard::new(parent_file, c_name.clone());

    // SAFETY: `parent_file` is a verified open directory fd and `c_name` is NUL-terminated.
    let child_fd = unsafe {
        libc::openat(
            parent_file.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if child_fd < 0 {
        let err = io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "failed to open newly created {label} {} with O_DIRECTORY|O_NOFOLLOW",
                dir_path.display()
            )
        });
    }
    // SAFETY: `child_fd` was just returned by `libc::openat` and is exclusively owned here.
    let child_file = unsafe { fs::File::from_raw_fd(child_fd) };
    let meta = child_file
        .metadata()
        .with_context(|| format!("failed to fstat newly created {label} {}", dir_path.display()))?;
    if !meta.file_type().is_dir() {
        bail!(
            "newly created {label} path is not a directory: {}",
            dir_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "newly created {label} {} is owned by uid {} (expected euid {euid})",
            dir_path.display(),
            meta.uid()
        );
    }
    set_perms_fn(&child_file).with_context(|| {
        format!(
            "failed to enforce 0o700 on {label} {}",
            dir_path.display()
        )
    })?;
    clear_and_verify_no_unsafe_acl_on_fd(child_file.as_raw_fd(), &dir_path, label, true)?;
    cleanup.disarm();
    Ok((child_file, dir_path))
}

#[cfg(unix)]
fn create_private_subdir_at_parent_with_hook<F>(
    parent_dir: &Path,
    dir_name: &str,
    label: &str,
    set_perms_fn: F,
) -> Result<PathBuf>
where
    F: FnOnce(&fs::File) -> io::Result<()>,
{
    let parent_file = open_verified_parent_dir_no_acl(parent_dir, label)?;
    let (child_file, dir_path) = create_private_subdir_in_pinned_dir_with_hook(
        &parent_file,
        parent_dir,
        dir_name,
        label,
        set_perms_fn,
    )?;
    drop(child_file);
    Ok(dir_path)
}

#[cfg(unix)]
fn create_named_private_immutable_gen_dir_with_perms_hook<F>(
    manifest_dir: &Path,
    dir_name: &str,
    set_perms_fn: F,
) -> Result<PathBuf>
where
    F: FnOnce(&fs::File) -> io::Result<()>,
{
    create_private_subdir_at_parent_with_hook(
        manifest_dir,
        dir_name,
        "immutable generation directory",
        set_perms_fn,
    )
}

#[cfg(unix)]
fn create_named_private_immutable_gen_dir(manifest_dir: &Path, dir_name: &str) -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;
    create_named_private_immutable_gen_dir_with_perms_hook(manifest_dir, dir_name, |dir_file| {
        dir_file.set_permissions(fs::Permissions::from_mode(0o700))
    })
}

#[cfg(all(test, unix))]
fn create_private_immutable_gen_dir_with_perms_hook<F>(
    manifest_dir: &Path,
    stem: &str,
    set_perms_fn: F,
) -> Result<(String, PathBuf)>
where
    F: FnOnce(&fs::File) -> io::Result<()>,
{
    let dir_name = generate_immutable_gen_dir_name(stem)?;
    let dir_path =
        create_named_private_immutable_gen_dir_with_perms_hook(manifest_dir, &dir_name, set_perms_fn)?;
    Ok((dir_name, dir_path))
}


pub fn write_new_private_file_synced(path: &Path, data: &[u8], label: &str) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (data, label);
        Err(unsupported_non_unix_private_write_err(
            path,
            "create private generation file",
        ))
    }

    #[cfg(unix)]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::PermissionsExt as _;

        let file_name = path.file_name().ok_or_else(|| {
            anyhow!(
                "refusing to create immutable generation {label} without regular filename: {}",
                path.display()
            )
        })?;
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        // [R12-NS-H2] Verify parent directory has NO unsafe extended/POSIX ACL BEFORE creating
        // the private file, eliminating the open-before-ACL-clear race window!
        let parent_dir = open_verified_parent_dir_no_acl(parent, label)?;
        let c_name = CString::new(file_name.as_bytes()).map_err(|_| {
            anyhow!(
                "immutable generation {label} filename contains NUL byte: {}",
                path.display()
            )
        })?;

        // SAFETY: `parent_dir` is a verified ACL-free open directory fd, `c_name` is
        // NUL-terminated, and variadic mode is promoted to `libc::c_uint`.
        let fd = unsafe {
            libc::openat(
                parent_dir.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to create immutable generation {label} at {}",
                    path.display()
                )
            });
        }
        // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
        let mut file = unsafe { fs::File::from_raw_fd(fd) };
        let write_res: Result<()> = (|| {
            // [R11-NS-H3 + R12-NS-H2] Enforce 0o600 and verify/clear any extended ACL BEFORE
            // writing any secret bytes into the file.
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .with_context(|| {
                    format!(
                        "failed to fchmod 0600 immutable generation {label} at {}",
                        path.display()
                    )
                })?;
            clear_and_verify_no_unsafe_acl_on_fd(file.as_raw_fd(), path, label, false)?;
            file.write_all(data).with_context(|| {
                format!(
                    "failed to write immutable generation {label} at {}",
                    path.display()
                )
            })?;
            file.sync_all().with_context(|| {
                format!(
                    "failed to fsync immutable generation {label} at {}",
                    path.display()
                )
            })?;
            Ok(())
        })();
        drop(file);
        if let Err(err) = write_res {
            // SAFETY: `parent_dir` is valid and `c_name` is NUL-terminated.
            unsafe {
                libc::unlinkat(parent_dir.as_raw_fd(), c_name.as_ptr(), 0);
            }
            return Err(err);
        }
        Ok(())
    }
}

/// [R11-NS-M5 + R12-NS-M9] Compares two basenames inside `dir` using the directory's actual case
/// sensitivity AND filesystem identity (`fstatat(dir_fd, ..., AT_SYMLINK_NOFOLLOW)` + actual
/// directory-entry resolution on Unix):
/// - On case-sensitive volumes (including case-sensitive APFS and Linux):
///   - Distinct pure-ASCII names (`sample.json` vs `sample.JSON`) NEVER match.
///   - Non-ASCII Unicode normalization forms (NFC vs NFD on case-sensitive APFS) ARE checked via
///     `fstatat` `(st_dev, st_ino)` and unique on-disk directory-entry resolution so canonically-
///     equivalent APFS spellings match the exact same manifest owner (without conflating distinct
///     hard links)!
/// - On confirmed case-insensitive volumes, verifies matching `(dev, ino)` when both entries exist
///   as non-symlinks, falling back to ASCII case-insensitive comparison when at least one entry is
///   absent.
fn names_match_in_dir(dir: &Path, a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let case_sensitive = dir_is_case_sensitive(dir);
    if case_sensitive && a.is_ascii() && b.is_ascii() {
        return false;
    }

    #[cfg(unix)]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;

        let effective_dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        if let (Ok(c_dir), Ok(c_a), Ok(c_b)) = (
            CString::new(effective_dir.as_os_str().as_bytes()),
            CString::new(a),
            CString::new(b),
        ) {
            // SAFETY: `c_dir` is a valid NUL-terminated path.
            let dir_fd = unsafe {
                libc::open(
                    c_dir.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                )
            };
            if dir_fd >= 0 {
                // SAFETY: `dir_fd` was just returned by `libc::open` and is exclusively owned here.
                let dir_file = unsafe { fs::File::from_raw_fd(dir_fd) };
                let mut st_a: libc::stat = unsafe { std::mem::zeroed() };
                let mut st_b: libc::stat = unsafe { std::mem::zeroed() };
                // SAFETY: `dir_file` is an open dir fd, `c_a`/`c_b` are NUL-terminated, stats are writable.
                let rc_a = unsafe {
                    libc::fstatat(
                        dir_file.as_raw_fd(),
                        c_a.as_ptr(),
                        &mut st_a,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                let rc_b = unsafe {
                    libc::fstatat(
                        dir_file.as_raw_fd(),
                        c_b.as_ptr(),
                        &mut st_b,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if rc_a == 0
                    && rc_b == 0
                    && (st_a.st_mode & libc::S_IFMT) != libc::S_IFLNK
                    && (st_b.st_mode & libc::S_IFMT) != libc::S_IFLNK
                {
                    if st_a.st_dev != st_b.st_dev || st_a.st_ino != st_b.st_ino {
                        return false;
                    }
                    if !case_sensitive {
                        // [R13-M5] Only short-circuit equal `(dev, ino)` when `nlink == 1` (single
                        // unique directory entry in the entire filesystem). For multiply-linked
                        // inodes (`nlink > 1`), verify actual directory-entry identity so two
                        // distinct hard-link names (e.g. `run.json` and `run.summary.receipt.json`)
                        // pointing at the same inode cannot acquire the same manifest ownership!
                        if st_a.st_nlink == 1 && st_b.st_nlink == 1 {
                            return true;
                        }
                        if a.eq_ignore_ascii_case(b) {
                            return true;
                        }
                        let actual_a = resolve_actual_entry_basename_with_case(
                            &effective_dir.join(a),
                            a,
                            false,
                        );
                        let actual_b = resolve_actual_entry_basename_with_case(
                            &effective_dir.join(b),
                            b,
                            false,
                        );
                        return match (actual_a, actual_b) {
                            (Some(ref ea), Some(ref eb)) => {
                                ea == eb || ea.eq_ignore_ascii_case(eb)
                            }
                            _ => false,
                        };
                    }
                    // Case-sensitive volume (e.g. case-sensitive APFS with NFC vs NFD): confirm
                    // both spellings resolve to the exact same unique directory entry in `dir`
                    // rather than two separate hard links.
                    let actual_a =
                        resolve_actual_entry_basename_with_case(&effective_dir.join(a), a, true);
                    let actual_b =
                        resolve_actual_entry_basename_with_case(&effective_dir.join(b), b, true);
                    return actual_a.is_some() && actual_a == actual_b;
                }
            }
        }
    }

    if case_sensitive {
        false
    } else {
        a.eq_ignore_ascii_case(b)
    }
}

#[cfg(unix)]
fn split_existing_dir_identity_and_missing_suffix(
    path: &Path,
) -> Option<((u64, u64), Vec<std::ffi::OsString>)> {
    use std::os::unix::fs::MetadataExt as _;

    let mut cur = path;
    let mut suffix_rev: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match fs::metadata(cur) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return None;
                }
                suffix_rev.reverse();
                return Some(((meta.dev(), meta.ino()), suffix_rev));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let name = cur.file_name()?.to_os_string();
                suffix_rev.push(name);
                cur = cur.parent()?;
                if cur.as_os_str().is_empty() {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

/// [R9-NS-M9] Compares canonicalized parent directories by filesystem identity (`(dev, ino)` via
/// `fs::metadata` on Unix, or exact canonical path equality on non-Unix), NEVER folding ASCII case
/// across distinct existing directories on case-sensitive macOS APFS volumes. For unresolved
/// missing suffix components, requires exact component-for-component equality.
fn dirs_match_platform(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(unix)]
    {
        match (
            split_existing_dir_identity_and_missing_suffix(a),
            split_existing_dir_identity_and_missing_suffix(b),
        ) {
            (Some((id_a, suffix_a)), Some((id_b, suffix_b))) => {
                id_a == id_b && suffix_a == suffix_b
            }
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

enum GenVerifyOutcome<T = ()> {
    Ok(T),
    NotFound(anyhow::Error),
    Fatal(anyhow::Error),
}

/// [R11-NS-L10] Verified open private generation directory handle (`O_RDONLY | O_DIRECTORY |
/// O_NOFOLLOW | O_CLOEXEC`, owned by current EUID with `mode & 0o077 == 0` on Unix) so all
/// generation artifacts are opened relative to this exact descriptor via `openat`.
struct VerifiedGenDir {
    #[cfg(unix)]
    dir_file: fs::File,
    dir_path: PathBuf,
}

fn open_verified_gen_dir(gen_dir: &Path) -> GenVerifyOutcome<VerifiedGenDir> {
    #[cfg(unix)]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::MetadataExt as _;

        let c_dir = match CString::new(gen_dir.as_os_str().as_bytes()) {
            Ok(c) => c,
            Err(_) => {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "generation directory path contains NUL byte: {}",
                    gen_dir.display()
                ));
            }
        };
        // SAFETY: `c_dir` is a valid NUL-terminated path.
        let fd = unsafe {
            libc::open(
                c_dir.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation directory missing at {}",
                    gen_dir.display()
                )));
            }
            if err.raw_os_error() == Some(libc::ELOOP)
                || (err.raw_os_error() == Some(libc::ENOTDIR)
                    && fs::symlink_metadata(gen_dir)
                        .is_ok_and(|m| m.file_type().is_symlink()))
            {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "refusing to follow symlinked generation directory: {}",
                    gen_dir.display()
                ));
            }
            if err.raw_os_error() == Some(libc::ENOTDIR) {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "generation directory path is not a directory: {}",
                    gen_dir.display()
                ));
            }
            return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                "failed to open generation directory {}",
                gen_dir.display()
            )));
        }
        // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
        let dir_file = unsafe { fs::File::from_raw_fd(fd) };
        let meta = match dir_file.metadata() {
            Ok(m) => m,
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to fstat generation directory {}",
                    gen_dir.display()
                )));
            }
        };
        if !meta.file_type().is_dir() {
            return GenVerifyOutcome::Fatal(anyhow!(
                "generation directory path is not a directory: {}",
                gen_dir.display()
            ));
        }
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            return GenVerifyOutcome::Fatal(anyhow!(
                "generation directory {} is owned by uid {} (expected euid {euid})",
                gen_dir.display(),
                meta.uid()
            ));
        }
        let mode = meta.mode() & 0o777;
        if (mode & 0o077) != 0 {
            return GenVerifyOutcome::Fatal(anyhow!(
                "generation directory {} has overly permissive mode {:04o} (expected no group or world access)",
                gen_dir.display(),
                mode
            ));
        }
        // [R12-NS-M8] Reject any unsafe extended/POSIX ACL on the opened generation directory fd.
        if let Err(err) = verify_no_unsafe_acl_on_fd(
            dir_file.as_raw_fd(),
            gen_dir,
            "generation directory",
            true,
        ) {
            return GenVerifyOutcome::Fatal(err);
        }
        GenVerifyOutcome::Ok(VerifiedGenDir {
            dir_file,
            dir_path: gen_dir.to_path_buf(),
        })
    }

    #[cfg(not(unix))]
    {
        match fs::symlink_metadata(gen_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return GenVerifyOutcome::Fatal(anyhow!(
                        "refusing to follow symlinked generation directory: {}",
                        gen_dir.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return GenVerifyOutcome::Fatal(anyhow!(
                        "generation directory path is not a directory: {}",
                        gen_dir.display()
                    ));
                }
                GenVerifyOutcome::Ok(VerifiedGenDir {
                    dir_path: gen_dir.to_path_buf(),
                })
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation directory missing at {}",
                    gen_dir.display()
                )))
            }
            Err(err) => GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                "failed to stat generation directory {}",
                gen_dir.display()
            ))),
        }
    }
}

fn open_gen_file_verified(
    gen_dir: &VerifiedGenDir,
    file_name: &str,
    expected_hex: &str,
    max_bytes: usize,
    require_private_key_perms: bool,
    label: &str,
) -> GenVerifyOutcome<(fs::File, usize, [u8; 48])> {
    let display_path = gen_dir.dir_path.join(file_name);
    let expected = match decode_sha384_hex(expected_hex) {
        Ok(d) => d,
        Err(err) => {
            return GenVerifyOutcome::Fatal(
                err.context(format!("invalid {label} SHA-384 digest in generation manifest")),
            );
        }
    };

    #[cfg(unix)]
    let file = {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};

        let c_name = match CString::new(file_name) {
            Ok(c) => c,
            Err(_) => {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "generation {label} name contains NUL byte: {:?}",
                    file_name
                ));
            }
        };
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `gen_dir.dir_file` is a verified open directory fd, `c_name` is NUL-terminated.
        let stat_rc = unsafe {
            libc::fstatat(
                gen_dir.dir_file.as_raw_fd(),
                c_name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if stat_rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation {label} missing at {}",
                    display_path.display()
                )));
            }
            return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                "failed to fstatat generation {label} at {}",
                display_path.display()
            )));
        }
        let ftype = st.st_mode & libc::S_IFMT;
        if ftype == libc::S_IFLNK {
            return GenVerifyOutcome::Fatal(anyhow!(
                "refusing to read symlinked generation {label}: {}",
                display_path.display()
            ));
        }
        if ftype != libc::S_IFREG {
            return GenVerifyOutcome::Fatal(anyhow!(
                "generation {label} is not a regular file: {}",
                display_path.display()
            ));
        }

        // [R11-NS-L10] Open generation artifacts relative to the verified `gen_dir` descriptor!
        // SAFETY: `gen_dir.dir_file` is a verified open directory fd and `c_name` is NUL-terminated.
        let fd = unsafe {
            libc::openat(
                gen_dir.dir_file.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation {label} missing at {}",
                    display_path.display()
                )));
            }
            if err.raw_os_error() == Some(libc::ELOOP) {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "refusing to read symlinked generation {label}: {}",
                    display_path.display()
                ));
            }
            return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                "failed to openat generation {label} at {}",
                display_path.display()
            )));
        }
        // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
        unsafe { fs::File::from_raw_fd(fd) }
    };

    #[cfg(not(unix))]
    let file = {
        let lmeta = match fs::symlink_metadata(&display_path) {
            Ok(m) => m,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation {label} missing at {}",
                    display_path.display()
                )));
            }
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to stat generation {label} at {}",
                    display_path.display()
                )));
            }
        };
        if lmeta.file_type().is_symlink() {
            return GenVerifyOutcome::Fatal(anyhow!(
                "refusing to read symlinked generation {label}: {}",
                display_path.display()
            ));
        }
        if !lmeta.file_type().is_file() {
            return GenVerifyOutcome::Fatal(anyhow!(
                "generation {label} is not a regular file: {}",
                display_path.display()
            ));
        }
        match fs::File::open(&display_path) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return GenVerifyOutcome::NotFound(anyhow!(err).context(format!(
                    "generation {label} missing at {}",
                    display_path.display()
                )));
            }
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to open generation {label} at {}",
                    display_path.display()
                )));
            }
        }
    };

    let meta = match file.metadata() {
        Ok(m) => m,
        Err(err) => {
            return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                "failed to fstat generation {label} at {}",
                display_path.display()
            )));
        }
    };
    if !meta.is_file() {
        return GenVerifyOutcome::Fatal(anyhow!(
            "generation {label} is not a regular file: {}",
            display_path.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        if require_private_key_perms {
            use std::os::unix::fs::MetadataExt as _;
            // SAFETY: `geteuid()` has no preconditions and always succeeds.
            let euid = unsafe { libc::geteuid() };
            if meta.uid() != euid {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "generation {label} at {} is owned by uid {} (expected euid {euid})",
                    display_path.display(),
                    meta.uid()
                ));
            }
            let mode = meta.mode() & 0o777;
            if (mode & 0o077) != 0 {
                return GenVerifyOutcome::Fatal(anyhow!(
                    "generation {label} at {} has overly permissive mode {:04o} (expected no group or world access)",
                    display_path.display(),
                    mode
                ));
            }
        }
        // [R12-NS-M8] Reject any unsafe extended/POSIX ACL on opened generation artifacts
        // (especially `audit.key`) before accepting existing or imported bundles.
        if let Err(err) = verify_no_unsafe_acl_on_fd(
            file.as_raw_fd(),
            &display_path,
            &format!("generation {label}"),
            false,
        ) {
            return GenVerifyOutcome::Fatal(err);
        }
    }
    #[cfg(not(unix))]
    let _ = require_private_key_perms;

    if meta.len() > max_bytes as u64 {
        return GenVerifyOutcome::Fatal(anyhow!(
            "generation {label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
            display_path.display(),
            meta.len()
        ));
    }
    GenVerifyOutcome::Ok((file, meta.len() as usize, expected))
}

fn stream_verify_gen_file_sha384(
    gen_dir: &VerifiedGenDir,
    file_name: &str,
    expected_hex: &str,
    max_bytes: usize,
    require_private_key_perms: bool,
    label: &str,
) -> GenVerifyOutcome {
    let display_path = gen_dir.dir_path.join(file_name);
    let (mut file, _, expected) = match open_gen_file_verified(
        gen_dir,
        file_name,
        expected_hex,
        max_bytes,
        require_private_key_perms,
        label,
    ) {
        GenVerifyOutcome::Ok(v) => v,
        GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
        GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
    };

    let mut hasher = Sha384::new();
    let mut total: usize = 0;
    let mut buf = Zeroizing::new([0u8; 65_536]);
    loop {
        match file.read(&mut buf[..]) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                if total > max_bytes {
                    return GenVerifyOutcome::Fatal(anyhow!(
                        "generation {label} at {} exceeds maximum allowed size ({max_bytes} bytes)",
                        display_path.display()
                    ));
                }
                hasher.update(&buf[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to read generation {label} at {}",
                    display_path.display()
                )));
            }
        }
    }

    let digest = hasher.finalize();
    let mut actual = [0u8; 48];
    actual.copy_from_slice(&digest);
    if !bool::from(actual.ct_eq(&expected)) {
        return GenVerifyOutcome::Fatal(anyhow!(
            "generation {label} SHA-384 mismatch at {} (computed {} != manifest {})",
            display_path.display(),
            hex::encode(actual),
            expected_hex
        ));
    }
    GenVerifyOutcome::Ok(())
}

/// [R8-NS-M3 + R11-NS-L10] Opens a generation file via `openat(gen_dir_fd, file_name, O_NOFOLLOW)`,
/// validates regular-file / size / key metadata, reads its exact bytes AND verifies its SHA-384
/// digest from that SAME open descriptor.
fn read_and_verify_gen_file_bytes(
    gen_dir: &VerifiedGenDir,
    file_name: &str,
    expected_hex: &str,
    max_bytes: usize,
    label: &str,
) -> GenVerifyOutcome<Vec<u8>> {
    let display_path = gen_dir.dir_path.join(file_name);
    let (mut file, file_len, expected) = match open_gen_file_verified(
        gen_dir,
        file_name,
        expected_hex,
        max_bytes,
        false,
        label,
    ) {
        GenVerifyOutcome::Ok(v) => v,
        GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
        GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
    };

    let mut hasher = Sha384::new();
    let mut out = Vec::with_capacity(file_len.min(max_bytes).min(1 << 20));
    let mut buf = [0u8; 65_536];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let new_total = out.len().saturating_add(n);
                if new_total > max_bytes {
                    return GenVerifyOutcome::Fatal(anyhow!(
                        "generation {label} at {} exceeds maximum allowed size ({max_bytes} bytes)",
                        display_path.display()
                    ));
                }
                hasher.update(&buf[..n]);
                out.extend_from_slice(&buf[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to read generation {label} at {}",
                    display_path.display()
                )));
            }
        }
    }

    let digest = hasher.finalize();
    let mut actual = [0u8; 48];
    actual.copy_from_slice(&digest);
    if !bool::from(actual.ct_eq(&expected)) {
        return GenVerifyOutcome::Fatal(anyhow!(
            "generation {label} SHA-384 mismatch at {} (computed {} != manifest {})",
            display_path.display(),
            hex::encode(actual),
            expected_hex
        ));
    }
    GenVerifyOutcome::Ok(out)
}

/// [R8-NS-M3 + R11-NS-L10] Zeroizing variant of [`read_and_verify_gen_file_bytes`] for private
/// `audit.key` material, opened via `openat(gen_dir_fd, ...)` and enforcing `uid == euid` and
/// `mode & 0o077 == 0` on the open descriptor.
fn read_and_verify_gen_key_bytes(
    gen_dir: &VerifiedGenDir,
    file_name: &str,
    expected_hex: &str,
    max_bytes: usize,
    label: &str,
) -> GenVerifyOutcome<Zeroizing<Vec<u8>>> {
    let display_path = gen_dir.dir_path.join(file_name);
    let (mut file, file_len, expected) = match open_gen_file_verified(
        gen_dir,
        file_name,
        expected_hex,
        max_bytes,
        true,
        label,
    ) {
        GenVerifyOutcome::Ok(v) => v,
        GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
        GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
    };

    let mut hasher = Sha384::new();
    let mut out = Zeroizing::new(Vec::with_capacity(file_len.min(max_bytes)));
    let mut buf = Zeroizing::new([0u8; 1024]);
    loop {
        match file.read(&mut buf[..]) {
            Ok(0) => break,
            Ok(n) => {
                let new_total = out.len().saturating_add(n);
                if new_total > max_bytes {
                    return GenVerifyOutcome::Fatal(anyhow!(
                        "generation {label} at {} exceeds maximum allowed size ({max_bytes} bytes)",
                        display_path.display()
                    ));
                }
                hasher.update(&buf[..n]);
                out.extend_from_slice(&buf[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return GenVerifyOutcome::Fatal(anyhow!(err).context(format!(
                    "failed to read generation {label} at {}",
                    display_path.display()
                )));
            }
        }
    }

    let digest = hasher.finalize();
    let mut actual = [0u8; 48];
    actual.copy_from_slice(&digest);
    if !bool::from(actual.ct_eq(&expected)) {
        return GenVerifyOutcome::Fatal(anyhow!(
            "generation {label} SHA-384 mismatch at {} (computed {} != manifest {})",
            display_path.display(),
            hex::encode(actual),
            expected_hex
        ));
    }
    GenVerifyOutcome::Ok(out)
}

/// [R12-NS-M7] Losslessly encodes native Unix path bytes as lowercase hex so valid non-UTF-8
/// parent directories or filenames round-trip identically across crash recovery.
#[cfg_attr(not(unix), allow(dead_code))]
fn encode_path_bytes_hex(path: &Path) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        hex::encode(path.as_os_str().as_bytes())
    }
    #[cfg(not(unix))]
    {
        hex::encode(path.to_string_lossy().as_bytes())
    }
}

/// [R12-NS-M7] Decodes a hex-encoded native path stored inside [`StandaloneAuditTxMarker`].
fn decode_path_bytes_hex(hex_str: &str, label: &str) -> Result<PathBuf> {
    if hex_str.is_empty() {
        bail!("empty hex-encoded path for {label} in transaction marker");
    }
    let bytes = hex::decode(hex_str)
        .with_context(|| format!("invalid hex-encoded path for {label} in transaction marker"))?;
    if bytes.is_empty() || bytes.contains(&0) {
        bail!("invalid NUL or empty path bytes for {label} in transaction marker");
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt as _;
        Ok(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
    }
    #[cfg(not(unix))]
    {
        let s = String::from_utf8(bytes)
            .with_context(|| format!("non-UTF-8 path bytes for {label} on non-Unix platform"))?;
        Ok(PathBuf::from(s))
    }
}

/// [R11-NS-M8 + R12-NS-M6 + R12-NS-M7] Durable standalone & bundle-compatibility rotation
/// [R15-M6] Lifecycle phase recorded in [`StandaloneAuditTxMarker`] so plaintext key copies
/// (old-key backups, staged temps, restore temps, and unpublished generation directories) NEVER
/// exist without a durable recovery record and NEVER outlive marker retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StandaloneTxPhase {
    /// Marker durably synced BEFORE creating backup key copies, unpublished generation dirs, or
    /// staged/restore temp files. No live destination target has been modified yet.
    Preparing,
    /// Backups (if `had_prev`) are durably synced on disk; staging/rename/rollback may be in
    /// flight. Default when omitted for backward compatibility with pre-R15 markers.
    #[default]
    InFlight,
    /// All live destinations are ALREADY durably in their final state (committed or rolled back).
    /// Only durable removal of backup dir / temp files / superseded gen dirs remains before
    /// retiring `.tx.json`.
    CleanupOnly,
}

/// transaction marker written to `.{enc_name}.tx.json` under exclusive `.{enc_name}.lock` BEFORE
/// creating any key backups, unpublished generation dirs, or staging/restore files, and removed
/// ONLY AFTER all targets, parent directories, and temporary/backup key deletions are durably synced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StandaloneAuditTxMarker {
    version: u32,
    #[serde(default)]
    phase: StandaloneTxPhase,
    enc_path: String,
    key_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    enc_path_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    key_path_hex: Option<String>,
    enc_sha256: String,
    key_sha256: String,
    had_prev_enc: bool,
    had_prev_key: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary_path_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    had_prev_summary: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backup_summary_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prev_summary_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backup_dir_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backup_enc_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backup_key_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prev_enc_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prev_key_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    staged_enc_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    staged_key_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    staged_summary_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restore_enc_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restore_key_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restore_summary_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_gen_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    superseded_gen_dir: Option<String>,
}

impl StandaloneAuditTxMarker {
    #[cfg_attr(not(unix), allow(dead_code))]
    fn decoded_enc_path(&self) -> Result<PathBuf> {
        if let Some(ref hex_str) = self.enc_path_hex {
            decode_path_bytes_hex(hex_str, "enc_path_hex")
        } else {
            Ok(PathBuf::from(&self.enc_path))
        }
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn decoded_key_path(&self) -> Result<PathBuf> {
        if let Some(ref hex_str) = self.key_path_hex {
            decode_path_bytes_hex(hex_str, "key_path_hex")
        } else {
            Ok(PathBuf::from(&self.key_path))
        }
    }

    fn has_summary_target(&self) -> bool {
        self.summary_sha256.is_some()
            || self.summary_path.is_some()
            || self.summary_path_hex.is_some()
            || self.had_prev_summary.is_some()
            || self.backup_summary_file.is_some()
            || self.prev_summary_sha256.is_some()
            || self.staged_summary_file.is_some()
            || self.restore_summary_file.is_some()
            || self.pending_gen_dir.is_some()
            || self.superseded_gen_dir.is_some()
    }

    fn decoded_summary_path(&self) -> Result<Option<PathBuf>> {
        if let Some(ref hex_str) = self.summary_path_hex {
            Ok(Some(decode_path_bytes_hex(hex_str, "summary_path_hex")?))
        } else if let Some(ref s) = self.summary_path {
            Ok(Some(PathBuf::from(s)))
        } else {
            Ok(None)
        }
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
struct StandaloneTxContext<'a> {
    tx_path: &'a Path,
    enc_idx: usize,
    key_idx: usize,
    summary_idx: Option<usize>,
    /// Optional `(manifest_dir, superseded_gen_dir_name)` tracked inside `.tx.json` until
    /// durably deleted before marker retirement (`[R15-M6]`).
    superseded_gen_dir: Option<(&'a Path, &'a str)>,
}

fn sha256_bytes_raw(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

#[cfg_attr(not(unix), allow(dead_code))]
fn sha256_bytes_hex(bytes: &[u8]) -> String {
    hex::encode(sha256_bytes_raw(bytes))
}

fn decode_sha256_hex(hex_str: &str) -> Result<[u8; 32]> {
    if hex_str.len() != 64 {
        bail!("expected 64 hex chars for SHA-256 digest, got {}", hex_str.len());
    }
    let mut out = [0u8; 32];
    hex::decode_to_slice(hex_str, &mut out).context("invalid SHA-256 hex digest")?;
    Ok(out)
}

/// [R15-M4] Opens and hashes a regular file strictly relative to a pinned verified directory
/// descriptor (`openat` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`), returning
/// `Ok(None)` ONLY on `ENOENT`, and `Ok(Some((sha256, dev, ino)))` on success.
#[cfg(unix)]
fn sha256_regular_file_at_dirfd(
    dir_file: &fs::File,
    c_name: &std::ffi::CStr,
    display_path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Option<([u8; 32], u64, u64)>> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    // SAFETY: `dir_file` is an open verified directory fd and `c_name` is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dir_file.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        if err.raw_os_error() == Some(libc::ELOOP) {
            bail!("refusing to hash symlinked {label}: {}", display_path.display());
        }
        return Err(err)
            .with_context(|| format!("failed to openat {label} at {}", display_path.display()));
    }
    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
    let mut file = unsafe { fs::File::from_raw_fd(fd) };
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat {label} at {}", display_path.display()))?;
    if !meta.file_type().is_file() {
        bail!("{label} is not a regular file: {}", display_path.display());
    }
    if meta.len() > max_bytes as u64 {
        bail!(
            "{label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
            display_path.display(),
            meta.len()
        );
    }
    let mut hasher = Sha256::new();
    let mut total: usize = 0;
    let mut buf = Zeroizing::new([0u8; 65_536]);
    loop {
        match file.read(&mut buf[..]) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                if total > max_bytes {
                    bail!(
                        "{label} at {} exceeds maximum allowed size ({max_bytes} bytes)",
                        display_path.display()
                    );
                }
                hasher.update(&buf[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read {label} at {}", display_path.display()));
            }
        }
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(Some((out, meta.dev(), meta.ino())))
}

#[cfg(unix)]
fn parse_and_validate_standalone_tx_marker_bytes(
    raw: &[u8],
    tx_path: &Path,
) -> Result<StandaloneAuditTxMarker> {
    if raw.len() > MAX_STANDALONE_AUDIT_TX_BYTES {
        bail!(
            "standalone audit transaction marker {} exceeds maximum size ({MAX_STANDALONE_AUDIT_TX_BYTES} bytes)",
            tx_path.display()
        );
    }
    let marker: StandaloneAuditTxMarker = serde_json::from_slice(raw).with_context(|| {
        format!(
            "failed to parse standalone audit transaction marker JSON at {}",
            tx_path.display()
        )
    })?;
    if marker.version != STANDALONE_AUDIT_TX_VERSION {
        bail!(
            "unsupported standalone audit transaction marker version {} at {} (expected {STANDALONE_AUDIT_TX_VERSION})",
            marker.version,
            tx_path.display()
        );
    }
    if let Some(ref h) = marker.enc_path_hex {
        decode_path_bytes_hex(h, "enc_path_hex")
            .with_context(|| format!("invalid enc_path_hex in {}", tx_path.display()))?;
    }
    if let Some(ref h) = marker.key_path_hex {
        decode_path_bytes_hex(h, "key_path_hex")
            .with_context(|| format!("invalid key_path_hex in {}", tx_path.display()))?;
    }
    decode_sha256_hex(&marker.enc_sha256)
        .with_context(|| format!("invalid enc_sha256 in {}", tx_path.display()))?;
    decode_sha256_hex(&marker.key_sha256)
        .with_context(|| format!("invalid key_sha256 in {}", tx_path.display()))?;
    if let Some(ref h) = marker.prev_enc_sha256 {
        decode_sha256_hex(h)
            .with_context(|| format!("invalid prev_enc_sha256 in {}", tx_path.display()))?;
    }
    if let Some(ref h) = marker.prev_key_sha256 {
        decode_sha256_hex(h)
            .with_context(|| format!("invalid prev_key_sha256 in {}", tx_path.display()))?;
    }
    if marker.has_summary_target() {
        if let Some(ref h) = marker.summary_path_hex {
            decode_path_bytes_hex(h, "summary_path_hex")
                .with_context(|| format!("invalid summary_path_hex in {}", tx_path.display()))?;
        } else if marker.summary_path.as_deref().is_none_or(str::is_empty) {
            bail!(
                "bundle transaction marker {} missing summary_path/summary_path_hex",
                tx_path.display()
            );
        }
        let sum_hex = marker.summary_sha256.as_deref().ok_or_else(|| {
            anyhow!(
                "bundle transaction marker {} missing summary_sha256",
                tx_path.display()
            )
        })?;
        decode_sha256_hex(sum_hex)
            .with_context(|| format!("invalid summary_sha256 in {}", tx_path.display()))?;
        if marker.had_prev_summary.is_none() {
            bail!(
                "bundle transaction marker {} missing had_prev_summary",
                tx_path.display()
            );
        }
        if let Some(ref h) = marker.prev_summary_sha256 {
            decode_sha256_hex(h)
                .with_context(|| format!("invalid prev_summary_sha256 in {}", tx_path.display()))?;
        }
        if let Some(ref bfile) = marker.backup_summary_file
            && !is_safe_single_filename(bfile)
        {
            bail!(
                "invalid backup_summary_file {:?} in standalone audit transaction marker {}",
                bfile,
                tx_path.display()
            );
        }
        if let Some(ref sfile) = marker.staged_summary_file
            && !is_valid_staged_tmp_name(sfile)
        {
            bail!(
                "invalid staged_summary_file {:?} in standalone audit transaction marker {}",
                sfile,
                tx_path.display()
            );
        }
        if let Some(ref rfile) = marker.restore_summary_file
            && !is_valid_restore_tmp_name(rfile)
        {
            bail!(
                "invalid restore_summary_file {:?} in standalone audit transaction marker {}",
                rfile,
                tx_path.display()
            );
        }
        if let Some(ref gdir) = marker.pending_gen_dir
            && !is_valid_any_gen_dir_name(gdir)
        {
            bail!(
                "invalid pending_gen_dir {:?} in standalone audit transaction marker {}",
                gdir,
                tx_path.display()
            );
        }
        if let Some(ref gdir) = marker.superseded_gen_dir
            && !is_valid_any_gen_dir_name(gdir)
        {
            bail!(
                "invalid superseded_gen_dir {:?} in standalone audit transaction marker {}",
                gdir,
                tx_path.display()
            );
        }
    }
    if let Some(ref bdir) = marker.backup_dir_name
        && !is_valid_backup_dir_name(bdir)
    {
        bail!(
            "invalid backup_dir_name {:?} in standalone audit transaction marker {}",
            bdir,
            tx_path.display()
        );
    }
    if let Some(ref bfile) = marker.backup_enc_file
        && !is_safe_single_filename(bfile)
    {
        bail!(
            "invalid backup_enc_file {:?} in standalone audit transaction marker {}",
            bfile,
            tx_path.display()
        );
    }
    if let Some(ref bfile) = marker.backup_key_file
        && !is_safe_single_filename(bfile)
    {
        bail!(
            "invalid backup_key_file {:?} in standalone audit transaction marker {}",
            bfile,
            tx_path.display()
        );
    }
    if let Some(ref sfile) = marker.staged_enc_file
        && !is_valid_staged_tmp_name(sfile)
    {
        bail!(
            "invalid staged_enc_file {:?} in standalone audit transaction marker {}",
            sfile,
            tx_path.display()
        );
    }
    if let Some(ref sfile) = marker.staged_key_file
        && !is_valid_staged_tmp_name(sfile)
    {
        bail!(
            "invalid staged_key_file {:?} in standalone audit transaction marker {}",
            sfile,
            tx_path.display()
        );
    }
    if let Some(ref rfile) = marker.restore_enc_file
        && !is_valid_restore_tmp_name(rfile)
    {
        bail!(
            "invalid restore_enc_file {:?} in standalone audit transaction marker {}",
            rfile,
            tx_path.display()
        );
    }
    if let Some(ref rfile) = marker.restore_key_file
        && !is_valid_restore_tmp_name(rfile)
    {
        bail!(
            "invalid restore_key_file {:?} in standalone audit transaction marker {}",
            rfile,
            tx_path.display()
        );
    }
    Ok(marker)
}

#[cfg(unix)]
fn read_and_validate_standalone_tx_marker_at_dirfd(
    tx_dir_file: &fs::File,
    c_tx_name: &std::ffi::CStr,
    tx_path: &Path,
) -> Result<Option<(StandaloneAuditTxMarker, (u64, u64))>> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    // SAFETY: `tx_dir_file` is an open verified directory fd and `c_tx_name` is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            tx_dir_file.as_raw_fd(),
            c_tx_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        if err.raw_os_error() == Some(libc::ELOOP) {
            bail!(
                "refusing to read symlinked standalone audit transaction marker: {}",
                tx_path.display()
            );
        }
        return Err(err).with_context(|| {
            format!(
                "failed to openat standalone audit transaction marker {}",
                tx_path.display()
            )
        });
    }
    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
    let file = unsafe { fs::File::from_raw_fd(fd) };
    let meta = file.metadata().with_context(|| {
        format!(
            "failed to fstat standalone audit transaction marker {}",
            tx_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "standalone audit transaction marker is not a regular file: {}",
            tx_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "standalone audit transaction marker {} is owned by uid {} (expected euid {euid})",
            tx_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "standalone audit transaction marker {} has group/world-writable mode {:04o}",
            tx_path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(
        file.as_raw_fd(),
        tx_path,
        "standalone audit transaction marker",
        false,
    )?;
    if meta.len() > MAX_STANDALONE_AUDIT_TX_BYTES as u64 {
        bail!(
            "standalone audit transaction marker {} exceeds maximum size ({MAX_STANDALONE_AUDIT_TX_BYTES} bytes)",
            tx_path.display()
        );
    }
    let inode = (meta.dev(), meta.ino());
    let mut limited = file.take((MAX_STANDALONE_AUDIT_TX_BYTES as u64).saturating_add(1));
    let mut raw = Vec::new();
    limited.read_to_end(&mut raw).with_context(|| {
        format!(
            "failed to read standalone audit transaction marker {}",
            tx_path.display()
        )
    })?;
    let marker = parse_and_validate_standalone_tx_marker_bytes(&raw, tx_path)?;
    Ok(Some((marker, inode)))
}

#[cfg(unix)]
fn write_standalone_tx_marker_in_pinned_dir(
    tx_dir_file: &fs::File,
    tx_parent_path: &Path,
    c_tx_name: &CString,
    tx_path: &Path,
    marker: &StandaloneAuditTxMarker,
    _fail_post_rename_sync: bool,
) -> Result<StagedCommitOutcome> {
    let marker_bytes = serde_json::to_vec_pretty(marker)
        .context("serialize standalone audit transaction marker JSON")?;
    if marker_bytes.len() > MAX_STANDALONE_AUDIT_TX_BYTES {
        bail!(
            "standalone audit transaction marker size ({} bytes) exceeds maximum ({MAX_STANDALONE_AUDIT_TX_BYTES} bytes)",
            marker_bytes.len()
        );
    }
    let tx_tmp_name = generate_staged_tmp_name(
        tx_path.file_name().unwrap_or_default(),
        "standalone audit transaction marker",
    )?;
    let staged_tx = stage_private_temp_file_in_pinned_dir(
        tx_dir_file,
        tx_parent_path,
        c_tx_name.clone(),
        tx_tmp_name,
        &marker_bytes,
        "standalone audit transaction marker",
    )?;
    Ok(staged_tx.commit_detailed(
        tx_path,
        "standalone audit transaction marker",
        #[cfg(test)]
        _fail_post_rename_sync,
    ))
}

#[cfg(unix)]
fn unlink_verified_tx_marker_in_pinned_dir(
    tx_dir_file: &fs::File,
    tx_parent_path: &Path,
    c_tx_name: &std::ffi::CStr,
    tx_path: &Path,
    expected_inode: Option<(u64, u64)>,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;

    if let Some((exp_dev, exp_ino)) = expected_inode {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                tx_dir_file.as_raw_fd(),
                c_tx_name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                sync_dir_file(
                    tx_dir_file,
                    tx_parent_path,
                    "standalone audit transaction marker parent",
                )?;
                return Ok(());
            }
            return Err(err).with_context(|| {
                format!(
                    "failed to re-stat standalone audit transaction marker {} before unlink",
                    tx_path.display()
                )
            });
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG
            || st.st_dev as u64 != exp_dev
            || st.st_ino as u64 != exp_ino
        {
            bail!(
                "standalone audit transaction marker {} changed identity before unlink (expected ({exp_dev}, {exp_ino}), got ({}, {}))",
                tx_path.display(),
                st.st_dev as u64,
                st.st_ino as u64
            );
        }
    }

    let rc = unsafe { libc::unlinkat(tx_dir_file.as_raw_fd(), c_tx_name.as_ptr(), 0) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::ENOENT) {
            return Err(err).with_context(|| {
                format!(
                    "failed to remove standalone audit transaction marker {}",
                    tx_path.display()
                )
            });
        }
    }
    sync_dir_file(
        tx_dir_file,
        tx_parent_path,
        "standalone audit transaction marker parent",
    )?;
    Ok(())
}

#[cfg(unix)]
fn open_verified_backup_dir_in_pinned_parent(
    backup_parent_file: &fs::File,
    backup_parent_path: &Path,
    backup_dir_name: &str,
) -> Result<Option<(fs::File, CString, PathBuf)>> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    let c_bdir = CString::new(backup_dir_name)
        .map_err(|_| anyhow!("backup directory name contains NUL byte: {backup_dir_name:?}"))?;
    let bdir_path = backup_parent_path.join(backup_dir_name);
    // SAFETY: `backup_parent_file` is an open verified directory fd and `c_bdir` is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            backup_parent_file.as_raw_fd(),
            c_bdir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to openat standalone backup directory {} for crash recovery",
                bdir_path.display()
            )
        });
    }
    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
    let dir_file = unsafe { fs::File::from_raw_fd(fd) };
    let meta = dir_file.metadata().with_context(|| {
        format!(
            "failed to fstat standalone backup directory {}",
            bdir_path.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "standalone backup path is not a directory: {}",
            bdir_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "standalone backup directory {} is owned by uid {} (expected euid {euid})",
            bdir_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o077) != 0 {
        bail!(
            "standalone backup directory {} has overly permissive mode {:04o} (expected 0o700)",
            bdir_path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(
        dir_file.as_raw_fd(),
        &bdir_path,
        "standalone backup directory",
        true,
    )?;
    Ok(Some((dir_file, c_bdir, bdir_path)))
}


fn read_and_validate_standalone_tx_marker(
    tx_path: &Path,
) -> Result<Option<StandaloneAuditTxMarker>> {
    let lmeta = match fs::symlink_metadata(tx_path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to stat standalone audit transaction marker {}",
                    tx_path.display()
                )
            });
        }
    };
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to read symlinked standalone audit transaction marker: {}",
            tx_path.display()
        );
    }
    if !lmeta.file_type().is_file() {
        bail!(
            "standalone audit transaction marker is not a regular file: {}",
            tx_path.display()
        );
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let file = opts.open(tx_path).with_context(|| {
        format!(
            "failed to open standalone audit transaction marker {}",
            tx_path.display()
        )
    })?;
    let meta = file.metadata().with_context(|| {
        format!(
            "failed to fstat standalone audit transaction marker {}",
            tx_path.display()
        )
    })?;
    if !meta.is_file() {
        bail!(
            "standalone audit transaction marker is not a regular file: {}",
            tx_path.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::MetadataExt as _;
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            bail!(
                "standalone audit transaction marker {} is owned by uid {} (expected euid {euid})",
                tx_path.display(),
                meta.uid()
            );
        }
        let mode = meta.mode() & 0o777;
        if (mode & 0o022) != 0 {
            bail!(
                "standalone audit transaction marker {} has group/world-writable mode {:04o}",
                tx_path.display(),
                mode
            );
        }
        // [R13-H4] Reject any unsafe extended/POSIX/NFSv4 ACL on `.tx.json` before trusting it.
        verify_no_unsafe_acl_on_fd(
            file.as_raw_fd(),
            tx_path,
            "standalone audit transaction marker",
            false,
        )?;
    }
    if meta.len() > MAX_STANDALONE_AUDIT_TX_BYTES as u64 {
        bail!(
            "standalone audit transaction marker {} exceeds maximum size ({MAX_STANDALONE_AUDIT_TX_BYTES} bytes)",
            tx_path.display()
        );
    }

    let mut limited = file.take((MAX_STANDALONE_AUDIT_TX_BYTES as u64).saturating_add(1));
    let mut raw = Vec::new();
    limited.read_to_end(&mut raw).with_context(|| {
        format!(
            "failed to read standalone audit transaction marker {}",
            tx_path.display()
        )
    })?;
    if raw.len() > MAX_STANDALONE_AUDIT_TX_BYTES {
        bail!(
            "standalone audit transaction marker {} exceeds maximum size ({MAX_STANDALONE_AUDIT_TX_BYTES} bytes)",
            tx_path.display()
        );
    }

    let raw_marker: StandaloneAuditTxMarker = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "failed to parse standalone audit transaction marker JSON at {}",
            tx_path.display()
        )
    })?;
    #[cfg(unix)]
    {
        let _ = raw_marker;
        return Ok(Some(parse_and_validate_standalone_tx_marker_bytes(&raw, tx_path)?));
    }
    #[cfg(not(unix))]
    {
        let marker = raw_marker;
        if marker.version != STANDALONE_AUDIT_TX_VERSION {
            bail!(
                "unsupported standalone audit transaction marker version {} at {} (expected {STANDALONE_AUDIT_TX_VERSION})",
                marker.version,
                tx_path.display()
            );
        }
        Ok(Some(marker))
    }
}


/// [R11-NS-M8 + R12-NS-M4 + R12-NS-M5 + R12-NS-M6 + R12-NS-M7 + R15-M4 + R15-M6 + R15-M7]
/// Recovers any stale `.{enc_name}.tx.json` left behind by a crashed standalone (2-target) OR
/// bundle-compatibility (3-target, including `summary` and pending/superseded gen dirs) rotation
/// while the caller holds exclusive `.{enc_name}.lock`:
/// - Opens and verifies EVERY recovery parent directory descriptor (`tx_parent`, `backup_parent`,
///   each target parent, and `manifest_parent` when applicable) via `open_verified_parent_dir_no_acl`
///   BEFORE hashing, planning, or mutating anything, retaining those descriptors through rollback
///   and cleanup without collapsing distinct paths by `(dev, ino)` (`[R15-M4]`).
/// - Opens and hashes targets/backups strictly relative to retained dirfds (`O_NOFOLLOW`) and
///   rechecks target and marker entry identity `(dev, ino)` immediately before mutation (`[R15-M4]`).
/// - Propagates ALL unexpected I/O errors during staged/restore temp and backup cleanup (ignoring
///   only `ENOENT`), retaining `.tx.json` for retry rather than leaving plaintext keys behind
///   (`[R15-M7]`).
/// - Handles `Preparing`, `CleanupOnly`, and `InFlight` phases so plaintext key copies (backups,
///   staged temps, restore temps, unpublished/superseded gen dirs) are ALWAYS durably removed and
///   their parent directories `fsync`ed BEFORE `.tx.json` is unlinked (`[R15-M6]`).
#[cfg(unix)]
fn recover_stale_standalone_audit_tx(
    tx_path: &Path,
    backup_parent: &Path,
    enc_path: &Path,
    key_path: &Path,
    expected_summary_path: Option<&Path>,
) -> Result<()> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::MetadataExt as _;

    struct TxTargetSpec {
        path: PathBuf,
        parent_path: PathBuf,
        parent_dir_file: fs::File,
        dst_name: CString,
        expected_new_sha256: [u8; 32],
        had_prev: bool,
        backup_file_name: Option<String>,
        staged_file_name: Option<String>,
        restore_file_name: Option<String>,
        prev_sha256: Option<[u8; 32]>,
        max_bytes: usize,
        label: &'static str,
    }

    enum TargetRecoveryAction {
        RestoreBackup {
            backup_c_name: CString,
            backup_display: PathBuf,
            observed_target_inode: Option<(u64, u64)>,
        },
        UnlinkInstalledStagedFile {
            expected_inode: (u64, u64),
        },
        AlreadyAbsent,
    }

    let tx_parent = match tx_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let tx_name_os = tx_path.file_name().ok_or_else(|| {
        anyhow!(
            "standalone audit transaction marker path {} has no file name",
            tx_path.display()
        )
    })?;
    let c_tx_name = CString::new(tx_name_os.as_bytes()).map_err(|_| {
        anyhow!(
            "standalone audit transaction marker name contains NUL byte: {}",
            tx_path.display()
        )
    })?;
    let tx_parent_dir =
        open_verified_parent_dir_no_acl(tx_parent, "standalone audit transaction marker")?;

    let Some((mut marker, mut tx_inode)) =
        read_and_validate_standalone_tx_marker_at_dirfd(&tx_parent_dir, &c_tx_name, tx_path)
            .with_context(|| {
                format!(
                    "interrupted standalone audit rotation detected at {} (unreadable/corrupt marker)",
                    tx_path.display()
                )
            })?
    else {
        return Ok(());
    };

    let marker_enc_path = marker.decoded_enc_path()?;
    let marker_key_path = marker.decoded_key_path()?;
    let marker_sum_path_opt = marker.decoded_summary_path()?;

    // [R15-M4] Open & verify EVERY recovery parent directory BEFORE planning, hashing, or
    // mutating ANY file on disk, retaining each descriptor independently through rollback!
    let backup_parent_dir =
        open_verified_parent_dir_no_acl(backup_parent, "standalone backup parent directory")?;

    let pin_target_parent = |path: &Path, label: &str| -> Result<(PathBuf, fs::File, CString)> {
        if path_has_directory_form_suffix(path) {
            bail!(
                "refusing transaction recovery for directory-form {label} path: {}",
                path.display()
            );
        }
        let fname = path.file_name().ok_or_else(|| {
            anyhow!(
                "recovery {label} path {} has no regular file name",
                path.display()
            )
        })?;
        let c_name = CString::new(fname.as_bytes()).map_err(|_| {
            anyhow!(
                "recovery {label} file name contains NUL byte: {}",
                path.display()
            )
        })?;
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let parent_dir_file = open_verified_parent_dir_no_acl(parent, label)?;
        Ok((parent.to_path_buf(), parent_dir_file, c_name))
    };

    let (enc_parent_path, enc_parent_dir, enc_dst_name) =
        pin_target_parent(enc_path, "encrypted audit archive")?;
    let (key_parent_path, key_parent_dir, key_dst_name) =
        pin_target_parent(key_path, "audit archive key")?;

    let mut targets: Vec<TxTargetSpec> = Vec::with_capacity(3);
    targets.push(TxTargetSpec {
        path: enc_path.to_path_buf(),
        parent_path: enc_parent_path,
        parent_dir_file: enc_parent_dir,
        dst_name: enc_dst_name,
        expected_new_sha256: decode_sha256_hex(&marker.enc_sha256)?,
        had_prev: marker.had_prev_enc,
        backup_file_name: marker.backup_enc_file.clone(),
        staged_file_name: marker.staged_enc_file.clone(),
        restore_file_name: marker.restore_enc_file.clone(),
        prev_sha256: marker
            .prev_enc_sha256
            .as_deref()
            .map(decode_sha256_hex)
            .transpose()?,
        max_bytes: MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES,
        label: "encrypted audit archive",
    });
    targets.push(TxTargetSpec {
        path: key_path.to_path_buf(),
        parent_path: key_parent_path,
        parent_dir_file: key_parent_dir,
        dst_name: key_dst_name,
        expected_new_sha256: decode_sha256_hex(&marker.key_sha256)?,
        had_prev: marker.had_prev_key,
        backup_file_name: marker.backup_key_file.clone(),
        staged_file_name: marker.staged_key_file.clone(),
        restore_file_name: marker.restore_key_file.clone(),
        prev_sha256: marker
            .prev_key_sha256
            .as_deref()
            .map(decode_sha256_hex)
            .transpose()?,
        max_bytes: MAX_AUDIT_KEY_FILE_BYTES,
        label: "audit archive key",
    });
    if marker.has_summary_target() {
        let marker_sum_path = marker_sum_path_opt.as_ref().ok_or_else(|| {
            anyhow!(
                "bundle transaction marker {} missing summary target path",
                tx_path.display()
            )
        })?;
        // [R13-H4] NEVER recover a 3-file marker referencing a summary path when the caller
        // supplied only `(enc_path, key_path)` (`expected_summary_path == None`) or supplied a
        // DIFFERENT summary path! Refuse to touch any file outside caller request & held locks.
        let Some(req_sum_path) = expected_summary_path else {
            bail!(
                "interrupted 3-file bundle transaction detected at {} referencing summary target {}; \
                 refusing to recover outside caller's requested targets and bundle lock",
                tx_path.display(),
                marker_sum_path.display()
            );
        };
        if !paths_refer_to_same_dir_entry(marker_sum_path, req_sum_path)? {
            bail!(
                "interrupted 3-file bundle transaction detected at {} for different summary target {} \
                 (expected {}); refusing to recover or modify unrelated summary file",
                tx_path.display(),
                marker_sum_path.display(),
                req_sum_path.display()
            );
        }
        let sum_hex = marker.summary_sha256.as_deref().ok_or_else(|| {
            anyhow!(
                "bundle transaction marker {} missing summary_sha256",
                tx_path.display()
            )
        })?;
        let had_prev_sum = marker.had_prev_summary.ok_or_else(|| {
            anyhow!(
                "bundle transaction marker {} missing had_prev_summary",
                tx_path.display()
            )
        })?;
        let (sum_parent_path, sum_parent_dir, sum_dst_name) =
            pin_target_parent(req_sum_path, "summary receipt")?;
        targets.push(TxTargetSpec {
            path: req_sum_path.to_path_buf(),
            parent_path: sum_parent_path,
            parent_dir_file: sum_parent_dir,
            dst_name: sum_dst_name,
            expected_new_sha256: decode_sha256_hex(sum_hex)?,
            had_prev: had_prev_sum,
            backup_file_name: marker.backup_summary_file.clone(),
            staged_file_name: marker.staged_summary_file.clone(),
            restore_file_name: marker.restore_summary_file.clone(),
            prev_sha256: marker
                .prev_summary_sha256
                .as_deref()
                .map(decode_sha256_hex)
                .transpose()?,
            max_bytes: MAX_GEN_SUMMARY_FILE_BYTES,
            label: "summary receipt",
        });
    }

    // If this bundle marker tracks a pending or superseded generation directory, pin and verify
    // `manifest_dir` UPFRONT before planning or mutating anything!
    let manifest_gen_cleanup_ctx: Option<(PathBuf, fs::File, PathBuf, CString)> =
        if marker.pending_gen_dir.is_some() || marker.superseded_gen_dir.is_some() {
            let req_sum_path = expected_summary_path.ok_or_else(|| {
                anyhow!(
                    "bundle transaction marker {} references generation directory without summary target",
                    tx_path.display()
                )
            })?;
            let (_, manifest_path, _) = bundle_stem_and_sidecar_paths(req_sum_path)?;
            let manifest_dir = match manifest_path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                _ => PathBuf::from("."),
            };
            let mname = manifest_path.file_name().ok_or_else(|| {
                anyhow!(
                    "bundle manifest path {} has no file name",
                    manifest_path.display()
                )
            })?;
            let c_mname = CString::new(mname.as_bytes()).map_err(|_| {
                anyhow!(
                    "bundle manifest name contains NUL byte: {}",
                    manifest_path.display()
                )
            })?;
            let manifest_dir_file =
                open_verified_parent_dir_no_acl(&manifest_dir, "bundle generation manifest")?;
            Some((manifest_dir, manifest_dir_file, manifest_path, c_mname))
        } else {
            None
        };

    // [R14-M1] Verify requested targets match the marker's lossless recorded targets by BOTH
    // parent directory identity AND directory-entry name (rejecting distinct hard-link names even
    // when they share an inode!) BEFORE mutating anything or clearing the marker!
    let mut targets_match_marker = paths_refer_to_same_dir_entry(&marker_enc_path, enc_path)?
        && paths_refer_to_same_dir_entry(&marker_key_path, key_path)?;
    if targets_match_marker && marker.has_summary_target() {
        targets_match_marker = match (marker_sum_path_opt.as_ref(), expected_summary_path) {
            (Some(marker_sum), Some(req_sum)) => {
                paths_refer_to_same_dir_entry(marker_sum, req_sum)?
            }
            _ => false,
        };
    }

    let sync_pinned_target_parents = |targets: &[TxTargetSpec], purpose: &str| -> Result<()> {
        for t in targets {
            sync_dir_file(&t.parent_dir_file, &t.parent_path, purpose)?;
        }
        Ok(())
    };

    // [R15-M6] Durably cleans up any unpublished `pending_gen_dir` (when live manifest does NOT
    // point to it) and any `superseded_gen_dir` (when live manifest points elsewhere) strictly
    // through the pinned `manifest_dir_file` BEFORE retiring `.tx.json`.
    let cleanup_tracked_gen_dirs_durable = |marker: &StandaloneAuditTxMarker| -> Result<()> {
        let Some((manifest_dir, manifest_dir_file, manifest_path, c_mname)) =
            manifest_gen_cleanup_ctx.as_ref()
        else {
            return Ok(());
        };
        let live_gen_dir: Option<String> = {
            let fd = unsafe {
                libc::openat(
                    manifest_dir_file.as_raw_fd(),
                    c_mname.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOENT) {
                    None
                } else {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to open bundle manifest {} during transaction recovery",
                            manifest_path.display()
                        )
                    });
                }
            } else {
                let file = unsafe { fs::File::from_raw_fd(fd) };
                let meta = file.metadata().with_context(|| {
                    format!(
                        "failed to fstat bundle manifest {} during transaction recovery",
                        manifest_path.display()
                    )
                })?;
                if !meta.file_type().is_file() || meta.len() > MAX_BUNDLE_GEN_MANIFEST_BYTES as u64
                {
                    bail!(
                        "invalid bundle manifest {} during transaction recovery",
                        manifest_path.display()
                    );
                }
                let mut raw = Vec::new();
                file.take((MAX_BUNDLE_GEN_MANIFEST_BYTES as u64).saturating_add(1))
                    .read_to_end(&mut raw)
                    .with_context(|| {
                        format!(
                            "failed to read bundle manifest {} during transaction recovery",
                            manifest_path.display()
                        )
                    })?;
                let parsed: BundleGenerationManifest =
                    serde_json::from_slice(&raw).with_context(|| {
                        format!(
                            "failed to parse bundle manifest {} during transaction recovery",
                            manifest_path.display()
                        )
                    })?;
                Some(parsed.generation_dir)
            }
        };

        if let Some(ref pending) = marker.pending_gen_dir
            && live_gen_dir.as_deref() != Some(pending.as_str())
        {
            remove_known_gen_dir_in_pinned_parent_durable(
                manifest_dir_file,
                manifest_dir,
                pending,
                "output directory (tx recovery unpublished gen cleanup)",
            )?;
        }
        if let Some(ref superseded) = marker.superseded_gen_dir
            && live_gen_dir.is_some()
            && live_gen_dir.as_deref() != Some(superseded.as_str())
        {
            // Ensure manifest publication is durably synced before deleting the superseded gen!
            sync_dir_file(
                manifest_dir_file,
                manifest_dir,
                "output directory (manifest durability before superseded gen cleanup)",
            )?;
            remove_known_gen_dir_in_pinned_parent_durable(
                manifest_dir_file,
                manifest_dir,
                superseded,
                "output directory (tx recovery superseded gen cleanup)",
            )?;
        }
        Ok(())
    };

    // [R15-M6] Durably deletes the recorded backup directory strictly through `backup_parent_dir`
    // BEFORE retiring `.tx.json`, propagating unexpected I/O errors!
    let cleanup_backup_dir_durable = |marker: &StandaloneAuditTxMarker,
                                      pinned_bdir: Option<&(fs::File, CString, PathBuf)>|
     -> Result<()> {
        let Some(ref bdir_name) = marker.backup_dir_name else {
            return Ok(());
        };
        let mut names: Vec<&str> = Vec::with_capacity(3);
        for maybe_name in [
            &marker.backup_enc_file,
            &marker.backup_key_file,
            &marker.backup_summary_file,
        ] {
            if let Some(fname) = maybe_name {
                names.push(fname.as_str());
            }
        }
        if let Some((bdir_file, c_bdir, bdir_path)) = pinned_bdir {
            return remove_backup_dir_in_pinned_parent_durable(
                &backup_parent_dir,
                backup_parent,
                bdir_file,
                c_bdir,
                bdir_path,
                &names,
                "output directory (tx recovery backup cleanup)",
            );
        }
        if let Some((bdir_file, c_bdir, bdir_path)) =
            open_verified_backup_dir_in_pinned_parent(&backup_parent_dir, backup_parent, bdir_name)?
        {
            remove_backup_dir_in_pinned_parent_durable(
                &backup_parent_dir,
                backup_parent,
                &bdir_file,
                &c_bdir,
                &bdir_path,
                &names,
                "output directory (tx recovery backup cleanup)",
            )?;
        }
        Ok(())
    };

    // [R13-M7 + R14-M2 + R14-M3 + R15-M4 + R15-M6 + R15-M7] Clean up any transaction-owned
    // staged AND restore temporary files strictly through each target's ALREADY-RETAINED verified
    // `parent_dir_file` BEFORE retiring `.tx.json`, propagating ALL unexpected I/O errors
    // (ignoring ONLY `ENOENT` when genuinely absent) so `.tx.json` is retained for retry rather
    // than silently leaving a plaintext key behind!
    let cleanup_staged_and_restore_temp_files =
        |targets: &[TxTargetSpec],
         pinned_bdir: Option<&(fs::File, CString, PathBuf)>,
         allow_committed_target_hardlink: bool,
         allow_partial_on_rollback: bool|
         -> Result<()> {
            // SAFETY: `geteuid()` has no preconditions and always succeeds.
            let euid = unsafe { libc::geteuid() };
            let mut synced_indices: Vec<usize> = Vec::new();

            for (t_idx, t) in targets.iter().enumerate() {
                let target_parent = t.parent_path.as_path();
                let dir_file = &t.parent_dir_file;

                // Collect both `staged_file_name` (expected digest = new) and `restore_file_name`
                // (expected digest = prev) for cleanup.
                let mut candidates: Vec<(&str, Option<[u8; 32]>, bool)> = Vec::with_capacity(2);
                if let Some(ref sname) = t.staged_file_name
                    && is_valid_staged_tmp_name(sname)
                {
                    candidates.push((sname.as_str(), Some(t.expected_new_sha256), false));
                }
                if let Some(ref rname) = t.restore_file_name
                    && is_valid_restore_tmp_name(rname)
                {
                    candidates.push((rname.as_str(), t.prev_sha256, true));
                }

                for (temp_name, expected_digest_opt, is_restore_temp) in candidates {
                    let temp_path = target_parent.join(temp_name);
                    if targets.iter().any(|other| {
                        paths_refer_to_same_dir_entry(&temp_path, &other.path).unwrap_or(true)
                    }) {
                        continue;
                    }
                    let c_temp = CString::new(temp_name).map_err(|_| {
                        anyhow!("temporary cleanup filename contains NUL byte: {temp_name:?}")
                    })?;

                    // SAFETY: `dir_file` is an open verified directory fd and `c_temp` is NUL-terminated.
                    let fd = unsafe {
                        libc::openat(
                            dir_file.as_raw_fd(),
                            c_temp.as_ptr(),
                            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                        )
                    };
                    if fd < 0 {
                        let err = io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::ENOENT) {
                            continue;
                        }
                        // [R15-M7] Propagate unexpected I/O errors (e.g. EACCES, EIO, ELOOP) so
                        // `.tx.json` is retained for retry rather than leaving a plaintext key!
                        return Err(err).with_context(|| {
                            format!(
                                "failed to openat transaction temp file {} during recovery cleanup",
                                temp_path.display()
                            )
                        });
                    }
                    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
                    let mut file = unsafe { fs::File::from_raw_fd(fd) };
                    let meta = file.metadata().with_context(|| {
                        format!(
                            "failed to fstat transaction temp file {} during recovery cleanup",
                            temp_path.display()
                        )
                    })?;
                    if !meta.file_type().is_file()
                        || meta.uid() != euid
                        || (meta.mode() & 0o7777) != 0o600
                        || meta.len() > t.max_bytes as u64
                    {
                        continue;
                    }

                    let shares_inode_with_target = || -> bool {
                        let mut t_st: libc::stat = unsafe { std::mem::zeroed() };
                        let rc = unsafe {
                            libc::fstatat(
                                dir_file.as_raw_fd(),
                                t.dst_name.as_ptr(),
                                &mut t_st,
                                libc::AT_SYMLINK_NOFOLLOW,
                            )
                        };
                        rc == 0
                            && (t_st.st_mode & libc::S_IFMT) == libc::S_IFREG
                            && t_st.st_dev as u64 == meta.dev()
                            && t_st.st_ino as u64 == meta.ino()
                            && t.path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .is_none_or(|base| !names_match_in_dir(target_parent, temp_name, base))
                    };
                    let shares_inode_with_backup = || -> bool {
                        let (Some((bdir_file, _, _)), Some(bname)) =
                            (pinned_bdir, t.backup_file_name.as_deref())
                        else {
                            return false;
                        };
                        let Ok(c_bname) = CString::new(bname) else {
                            return false;
                        };
                        let mut b_st: libc::stat = unsafe { std::mem::zeroed() };
                        let rc = unsafe {
                            libc::fstatat(
                                bdir_file.as_raw_fd(),
                                c_bname.as_ptr(),
                                &mut b_st,
                                libc::AT_SYMLINK_NOFOLLOW,
                            )
                        };
                        rc == 0
                            && (b_st.st_mode & libc::S_IFMT) == libc::S_IFREG
                            && b_st.st_dev as u64 == meta.dev()
                            && b_st.st_ino as u64 == meta.ino()
                    };

                    let nlink_ok = if meta.nlink() == 1 {
                        true
                    } else if !is_restore_temp && allow_committed_target_hardlink && meta.nlink() == 2
                    {
                        // Covers a crash on Linux `linkat(tmp, dst)` right before `unlinkat(tmp)`.
                        shares_inode_with_target()
                    } else if is_restore_temp && meta.nlink() <= 3 {
                        // A restore temp created via `linkat(bak, c_restore)` may share its inode
                        // with `bak` (nlink 2) or both `bak` and `target` (nlink 3).
                        shares_inode_with_backup() || shares_inode_with_target()
                    } else {
                        false
                    };
                    if !nlink_ok {
                        continue;
                    }

                    let must_verify_digest = !allow_partial_on_rollback
                        || (!is_restore_temp && meta.nlink() != 1);
                    if must_verify_digest {
                        let Some(expected_digest) = expected_digest_opt else {
                            drop(file);
                            continue;
                        };
                        let mut hasher = Sha256::new();
                        let mut total: usize = 0;
                        let mut buf = Zeroizing::new([0u8; 65_536]);
                        let mut oversized = false;
                        loop {
                            match file.read(&mut buf[..]) {
                                Ok(0) => break,
                                Ok(n) => {
                                    total = total.saturating_add(n);
                                    if total > t.max_bytes {
                                        oversized = true;
                                        break;
                                    }
                                    hasher.update(&buf[..n]);
                                }
                                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                                Err(err) => {
                                    // [R15-M7] Propagate unexpected read I/O errors!
                                    return Err(err).with_context(|| {
                                        format!(
                                            "failed to read transaction temp file {} during recovery cleanup",
                                            temp_path.display()
                                        )
                                    });
                                }
                            }
                        }
                        drop(file);
                        if oversized {
                            continue;
                        }
                        let digest = hasher.finalize();
                        if !bool::from(digest.as_slice().ct_eq(&expected_digest)) {
                            continue;
                        }
                    } else {
                        drop(file);
                    }

                    let mut st_now: libc::stat = unsafe { std::mem::zeroed() };
                    // SAFETY: `dir_file` is valid, `c_temp` is NUL-terminated, `st_now` is writable.
                    let st_rc = unsafe {
                        libc::fstatat(
                            dir_file.as_raw_fd(),
                            c_temp.as_ptr(),
                            &mut st_now,
                            libc::AT_SYMLINK_NOFOLLOW,
                        )
                    };
                    if st_rc != 0 {
                        let err = io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::ENOENT) {
                            continue;
                        }
                        // [R15-M7] Propagate unexpected `fstatat` I/O errors!
                        return Err(err).with_context(|| {
                            format!(
                                "failed to re-stat transaction temp file {} before unlink during recovery",
                                temp_path.display()
                            )
                        });
                    }
                    if (st_now.st_mode & libc::S_IFMT) != libc::S_IFREG
                        || st_now.st_dev as u64 != meta.dev()
                        || st_now.st_ino as u64 != meta.ino()
                    {
                        bail!(
                            "transaction temp file {} changed identity before unlink during recovery (preserving marker)",
                            temp_path.display()
                        );
                    }
                    // SAFETY: `dir_file` is valid and `c_temp` is NUL-terminated.
                    let unlink_rc = unsafe { libc::unlinkat(dir_file.as_raw_fd(), c_temp.as_ptr(), 0) };
                    if unlink_rc != 0 {
                        let err = io::Error::last_os_error();
                        if err.raw_os_error() != Some(libc::ENOENT) {
                            return Err(err).with_context(|| {
                                format!(
                                    "failed to unlink verified transaction temp file {} during recovery",
                                    temp_path.display()
                                )
                            });
                        }
                    } else if !synced_indices.contains(&t_idx) {
                        synced_indices.push(t_idx);
                    }
                }
            }
            for t_idx in synced_indices {
                sync_dir_file(
                    &targets[t_idx].parent_dir_file,
                    &targets[t_idx].parent_path,
                    "output directory (tx staged temp cleanup)",
                )?;
            }
            Ok(())
        };

    // [R15-M6] Phase-aware crash recovery for `Preparing` and `CleanupOnly`:
    // - `Preparing`: crash occurred BEFORE any target file was modified (e.g. while populating an
    //   unpublished generation dir or creating old-key backups). Durably delete any unpublished
    //   generation dir, partial/complete backup dir, and staged/restore temps BEFORE retiring `.tx.json`!
    // - `CleanupOnly`: all destinations are ALREADY durably finalized (committed or rolled back).
    //   Finish durably deleting any remaining staged/restore temps, backup dir, and superseded gen
    //   dir BEFORE retiring `.tx.json`!
    if matches!(
        marker.phase,
        StandaloneTxPhase::Preparing | StandaloneTxPhase::CleanupOnly
    ) {
        if !targets_match_marker {
            bail!(
                "interrupted standalone audit rotation detected at {} for different targets \
                 ({}, {}); refusing to overwrite unrecovered transaction for ({}, {})",
                tx_path.display(),
                marker_enc_path.display(),
                marker_key_path.display(),
                enc_path.display(),
                key_path.display()
            );
        }
        let pinned_bdir = if let Some(ref bdir_name) = marker.backup_dir_name {
            open_verified_backup_dir_in_pinned_parent(&backup_parent_dir, backup_parent, bdir_name)?
        } else {
            None
        };
        cleanup_staged_and_restore_temp_files(&targets, pinned_bdir.as_ref(), false, true)?;
        cleanup_backup_dir_durable(&marker, pinned_bdir.as_ref())?;
        cleanup_tracked_gen_dirs_durable(&marker)?;
        unlink_verified_tx_marker_in_pinned_dir(
            &tx_parent_dir,
            tx_parent,
            &c_tx_name,
            tx_path,
            Some(tx_inode),
        )?;
        return Ok(());
    }

    // `StandaloneTxPhase::InFlight`:
    // Case A: Prior writer already installed ALL recorded destinations cleanly (2 for standalone,
    // 3 including summary for bundle compatibility) and crashed only before retiring the marker.
    // Check strictly through each target's retained `parent_dir_file`!
    let already_committed = targets_match_marker
        && targets.iter().all(|t| {
            sha256_regular_file_at_dirfd(
                &t.parent_dir_file,
                &t.dst_name,
                &t.path,
                t.max_bytes,
                t.label,
            )
            .ok()
            .flatten()
            .is_some_and(|(d, _, _)| bool::from(d.ct_eq(&t.expected_new_sha256)))
        });

    if already_committed {
        // [R14-M2 + R15-M6] Durably remove any verified staging/restore temps (including `nlink == 2`
        // hard link to a live plaintext key!), sync all target parent directories, durably remove
        // backup directory & superseded gen dir, and ONLY THEN unlink `.tx.json`!
        cleanup_staged_and_restore_temp_files(&targets, None, true, false)?;
        sync_pinned_target_parents(&targets, "audit transaction target parent (tx recovery)")?;
        cleanup_backup_dir_durable(&marker, None)?;
        cleanup_tracked_gen_dirs_durable(&marker)?;
        unlink_verified_tx_marker_in_pinned_dir(
            &tx_parent_dir,
            tx_parent,
            &c_tx_name,
            tx_path,
            Some(tx_inode),
        )?;
        return Ok(());
    }

    // Case B: Prior rotation was interrupted mid-flight -> Phase 1: perform COMPLETE
    // non-destructive validation of all target identities, required backup files, and ALL
    // on-disk destination digests strictly through RETAINED dirfds BEFORE mutating ANY file!
    if !targets_match_marker {
        bail!(
            "interrupted standalone audit rotation detected at {} for different targets \
             ({}, {}); refusing to overwrite unrecovered transaction for ({}, {})",
            tx_path.display(),
            marker_enc_path.display(),
            marker_key_path.display(),
            enc_path.display(),
            key_path.display()
        );
    }

    let any_had_prev = targets.iter().any(|t| t.had_prev);
    let pinned_backup_dir: Option<(fs::File, CString, PathBuf)> = if any_had_prev {
        let bdir_name = marker.backup_dir_name.as_deref().ok_or_else(|| {
            anyhow!(
                "cannot recover interrupted standalone audit rotation at {}: missing backup_dir_name for previous targets",
                tx_path.display()
            )
        })?;
        let opened = open_verified_backup_dir_in_pinned_parent(
            &backup_parent_dir,
            backup_parent,
            bdir_name,
        )
        .with_context(|| {
            format!(
                "cannot recover interrupted standalone audit rotation from {} (preserving marker)",
                tx_path.display()
            )
        })?
        .ok_or_else(|| {
            anyhow!(
                "cannot recover interrupted standalone audit rotation from {}: backup directory {} is missing (preserving marker)",
                tx_path.display(),
                backup_parent.join(bdir_name).display()
            )
        })?;
        Some(opened)
    } else if let Some(ref bdir_name) = marker.backup_dir_name {
        open_verified_backup_dir_in_pinned_parent(&backup_parent_dir, backup_parent, bdir_name)?
    } else {
        None
    };

    let mut plan: Vec<TargetRecoveryAction> = Vec::with_capacity(targets.len());
    for t in &targets {
        if t.had_prev {
            let (bdir_file, _, bdir_path) = pinned_backup_dir
                .as_ref()
                .expect("pinned_backup_dir is always Some when any_had_prev");
            let bfile_name = t.backup_file_name.as_deref().ok_or_else(|| {
                anyhow!(
                    "cannot recover interrupted standalone audit rotation at {}: missing backup file name for {}",
                    tx_path.display(),
                    t.label
                )
            })?;
            let c_bfile = CString::new(bfile_name).map_err(|_| {
                anyhow!("backup filename contains NUL byte: {bfile_name:?}")
            })?;
            let bfile_display = bdir_path.join(bfile_name);
            let (actual_prev, _, _) = sha256_regular_file_at_dirfd(
                bdir_file,
                &c_bfile,
                &bfile_display,
                t.max_bytes,
                &format!("backup {}", t.label),
            )
            .with_context(|| {
                format!(
                    "cannot recover interrupted standalone audit rotation from {} (preserving marker)",
                    tx_path.display()
                )
            })?
            .ok_or_else(|| {
                anyhow!(
                    "cannot recover interrupted standalone audit rotation from {}: missing backup file {} (preserving marker)",
                    tx_path.display(),
                    bfile_display.display()
                )
            })?;
            let expected_prev = t.prev_sha256.ok_or_else(|| {
                anyhow!(
                    "cannot recover interrupted standalone audit rotation at {}: missing prev_sha256 for {}",
                    tx_path.display(),
                    t.label
                )
            })?;
            if !bool::from(actual_prev.ct_eq(&expected_prev)) {
                bail!(
                    "cannot recover interrupted standalone audit rotation from {}: backup {} at {} failed SHA-256 verification",
                    tx_path.display(),
                    t.label,
                    bfile_display.display()
                );
            }
            // [R13-M2 + R15-M4] Validate destination strictly through retained `t.parent_dir_file`
            // (`openat` with `O_NOFOLLOW`) and record exact `(dev, ino)` for pre-mutation recheck!
            let observed_target_inode = match sha256_regular_file_at_dirfd(
                &t.parent_dir_file,
                &t.dst_name,
                &t.path,
                t.max_bytes,
                t.label,
            ) {
                Ok(Some((current_digest, dev, ino))) => {
                    let matches_prev = bool::from(current_digest.ct_eq(&expected_prev));
                    let matches_staged = bool::from(current_digest.ct_eq(&t.expected_new_sha256));
                    if !matches_prev && !matches_staged {
                        bail!(
                            "cannot recover interrupted standalone audit rotation from {}: destination {} ({}) contains independently modified contents matching neither previous nor staged transaction digest (preserving file and marker)",
                            tx_path.display(),
                            t.path.display(),
                            t.label
                        );
                    }
                    Some((dev, ino))
                }
                Ok(None) => None,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "cannot recover interrupted standalone audit rotation from {}: refusing to overwrite unverified {} at {} (preserving file and marker)",
                            tx_path.display(),
                            t.label,
                            t.path.display()
                        )
                    });
                }
            };
            plan.push(TargetRecoveryAction::RestoreBackup {
                backup_c_name: c_bfile,
                backup_display: bfile_display,
                observed_target_inode,
            });
        } else {
            // [R12-NS-M5 + R15-M4] For a previously-absent destination (`!had_prev`), open and
            // hash strictly through retained `t.parent_dir_file` and record `(dev, ino)` to
            // recheck immediately before `unlinkat`!
            match sha256_regular_file_at_dirfd(
                &t.parent_dir_file,
                &t.dst_name,
                &t.path,
                t.max_bytes,
                t.label,
            ) {
                Ok(None) => {
                    plan.push(TargetRecoveryAction::AlreadyAbsent);
                }
                Ok(Some((actual_digest, dev, ino))) => {
                    if !bool::from(actual_digest.ct_eq(&t.expected_new_sha256)) {
                        bail!(
                            "cannot recover interrupted standalone audit rotation from {}: independently created {} at {} does not match interrupted transaction digest (preserving file and marker)",
                            tx_path.display(),
                            t.label,
                            t.path.display()
                        );
                    }
                    plan.push(TargetRecoveryAction::UnlinkInstalledStagedFile {
                        expected_inode: (dev, ino),
                    });
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "cannot recover interrupted standalone audit rotation from {}: refusing to unlink unverified file at previously-absent {} {} (preserving file and marker)",
                            tx_path.display(),
                            t.label,
                            t.path.display()
                        )
                    });
                }
            }
        }
    }

    // [R15-M6] If recovering a legacy pre-R15 marker that lacks journaled `restore_*_file` names
    // for targets needing restore, persist newly chosen restore names into `.tx.json` FIRST before
    // creating any restore temporary file on disk!
    let mut needs_marker_restore_update = false;
    for (idx, (t, action)) in targets.iter_mut().zip(plan.iter()).enumerate() {
        if matches!(action, TargetRecoveryAction::RestoreBackup { .. })
            && t.restore_file_name.is_none()
        {
            let rname = generate_restore_tmp_name(
                t.path.file_name().unwrap_or_default(),
                t.label,
            )?;
            t.restore_file_name = Some(rname.clone());
            match idx {
                0 => marker.restore_enc_file = Some(rname),
                1 => marker.restore_key_file = Some(rname),
                2 => marker.restore_summary_file = Some(rname),
                _ => {}
            }
            needs_marker_restore_update = true;
        }
    }
    if needs_marker_restore_update {
        match write_standalone_tx_marker_in_pinned_dir(
            &tx_parent_dir,
            tx_parent,
            &c_tx_name,
            tx_path,
            &marker,
            false,
        )? {
            StagedCommitOutcome::Committed => {
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe {
                    libc::fstatat(
                        tx_parent_dir.as_raw_fd(),
                        c_tx_name.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                {
                    tx_inode = (st.st_dev as u64, st.st_ino as u64);
                }
            }
            StagedCommitOutcome::PreRenameErr(err)
            | StagedCommitOutcome::PostRenameSyncErr(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to journal restore temporary filenames in {} before rollback",
                        tx_path.display()
                    )
                });
            }
        }
    }

    // Phase 2: All targets, backups, and destinations passed validation -> execute rollback
    // strictly through retained dirfds WITH pre-mutation entry-identity rechecks!
    for (t, action) in targets.iter().zip(plan.into_iter()) {
        match action {
            TargetRecoveryAction::RestoreBackup {
                backup_c_name,
                backup_display,
                observed_target_inode,
            } => {
                let (bdir_file, _, _) = pinned_backup_dir
                    .as_ref()
                    .expect("pinned_backup_dir is always Some when restoring backup");
                let restore_name = t
                    .restore_file_name
                    .as_deref()
                    .expect("restore_file_name is journaled before Phase 2");
                restore_from_backup_in_pinned_dirs(
                    bdir_file,
                    &backup_c_name,
                    &backup_display,
                    &t.parent_dir_file,
                    &t.dst_name,
                    &t.path,
                    restore_name,
                    Some(observed_target_inode),
                    t.max_bytes as u64,
                    t.label,
                )?;
            }
            TargetRecoveryAction::UnlinkInstalledStagedFile {
                expected_inode: (exp_dev, exp_ino),
            } => {
                // [R15-M4] Recheck entry identity through retained `t.parent_dir_file` right
                // before `unlinkat` so a concurrently replaced file is NEVER unlinked!
                let mut st_now: libc::stat = unsafe { std::mem::zeroed() };
                let st_rc = unsafe {
                    libc::fstatat(
                        t.parent_dir_file.as_raw_fd(),
                        t.dst_name.as_ptr(),
                        &mut st_now,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if st_rc != 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::ENOENT) {
                        continue;
                    }
                    return Err(err).with_context(|| {
                        format!(
                            "failed to re-stat partial {} {} before unlink during crash recovery",
                            t.label,
                            t.path.display()
                        )
                    });
                }
                if (st_now.st_mode & libc::S_IFMT) != libc::S_IFREG
                    || st_now.st_dev as u64 != exp_dev
                    || st_now.st_ino as u64 != exp_ino
                {
                    bail!(
                        "refusing to unlink {} {} during crash recovery: entry identity changed after verification (expected ({exp_dev}, {exp_ino}), got ({}, {}))",
                        t.label,
                        t.path.display(),
                        st_now.st_dev as u64,
                        st_now.st_ino as u64
                    );
                }
                let rc = unsafe {
                    libc::unlinkat(t.parent_dir_file.as_raw_fd(), t.dst_name.as_ptr(), 0)
                };
                if rc != 0 {
                    let e = io::Error::last_os_error();
                    if e.raw_os_error() != Some(libc::ENOENT) {
                        return Err(e).with_context(|| {
                            format!(
                                "failed to remove partial {} {} during crash recovery",
                                t.label,
                                t.path.display()
                            )
                        });
                    }
                }
            }
            TargetRecoveryAction::AlreadyAbsent => {}
        }
    }

    // [R14-M2 + R14-M3 + R15-M6 + R15-M7] Durably remove any leftover transaction-owned staging
    // and restore temp files and sync all target parent dirs!
    cleanup_staged_and_restore_temp_files(&targets, pinned_backup_dir.as_ref(), false, true)?;
    sync_pinned_target_parents(
        &targets,
        "audit transaction target parent (tx rollback recovery)",
    )?;

    // [R15-M6] If backup dir or tracked gen dirs still need deletion, transition `.tx.json`
    // atomically to `CleanupOnly` FIRST (so a crash mid-backup-deletion remains cleanly
    // recoverable!), THEN durably delete backup dir & tracked gen dirs + fsync their parents,
    // and ONLY THEN retire `.tx.json`!
    if pinned_backup_dir.is_some()
        || marker.pending_gen_dir.is_some()
        || marker.superseded_gen_dir.is_some()
    {
        marker.phase = StandaloneTxPhase::CleanupOnly;
        match write_standalone_tx_marker_in_pinned_dir(
            &tx_parent_dir,
            tx_parent,
            &c_tx_name,
            tx_path,
            &marker,
            false,
        )? {
            StagedCommitOutcome::Committed => {
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe {
                    libc::fstatat(
                        tx_parent_dir.as_raw_fd(),
                        c_tx_name.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                {
                    tx_inode = (st.st_dev as u64, st.st_ino as u64);
                }
            }
            StagedCommitOutcome::PreRenameErr(err)
            | StagedCommitOutcome::PostRenameSyncErr(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to transition {} to cleanup_only before removing backup directory",
                        tx_path.display()
                    )
                });
            }
        }
        cleanup_backup_dir_durable(&marker, pinned_backup_dir.as_ref())?;
        cleanup_tracked_gen_dirs_durable(&marker)?;
    }

    unlink_verified_tx_marker_in_pinned_dir(
        &tx_parent_dir,
        tx_parent,
        &c_tx_name,
        tx_path,
        Some(tx_inode),
    )?;

    Ok(())
}

fn read_direct_bundle(
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
    hooks: &mut ReadHooks,
) -> Result<LockedGenerationBundle> {
    let summary_bytes =
        read_bounded_regular_file_nofollow(summary_path, MAX_GEN_SUMMARY_FILE_BYTES)
            .with_context(|| format!("failed to read summary receipt {}", summary_path.display()))?;
    hooks.after_summary();

    // [R10-NS-M8 + R11-NS-M8] Acquire a shared lock on the standalone audit writer's
    // `.{enc_name}.lock` sidecar (when present) across inspecting `.{enc_name}.tx.json` and
    // reading BOTH `enc_path` and `key_path`, and recheck after an unlocked read in case either
    // sidecar appeared mid-read during a first standalone `write_encrypted_audit_files` rotation.
    for attempt in 0..3usize {
        let audit_lock_path = standalone_audit_lock_path(enc_path).ok();
        let audit_tx_path = standalone_audit_tx_path(enc_path).ok();
        let use_audit_lock = audit_lock_path.as_ref().is_some_and(|lp| {
            !paths_refer_to_same_target(enc_path, lp).unwrap_or(false)
                && !paths_refer_to_same_target(key_path, lp).unwrap_or(false)
        });
        let use_audit_tx = audit_tx_path.as_ref().is_some_and(|tp| {
            !paths_refer_to_same_target(enc_path, tp).unwrap_or(false)
                && !paths_refer_to_same_target(key_path, tp).unwrap_or(false)
        });
        let audit_shared_lock = if use_audit_lock
            && let Some(ref lp) = audit_lock_path
        {
            acquire_bundle_flock_shared(lp, false)?
        } else {
            None
        };
        let had_audit_lock = audit_shared_lock.is_some();

        let tx_marker_res = if use_audit_tx
            && let Some(ref tp) = audit_tx_path
        {
            read_and_validate_standalone_tx_marker(tp).with_context(|| {
                format!(
                    "interrupted standalone audit rotation detected via {}",
                    tp.display()
                )
            })
        } else {
            Ok(None)
        };

        let mut effective_summary_bytes: Option<Vec<u8>> = None;
        let pair_res: Result<(Vec<u8>, Zeroizing<Vec<u8>>)> = match tx_marker_res {
            Err(err) => Err(err),
            Ok(tx_marker_opt) => {
                let enc_res =
                    read_bounded_regular_file_nofollow(enc_path, MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES)
                        .with_context(|| {
                            format!(
                                "failed to read encrypted audit archive {}",
                                enc_path.display()
                            )
                        });
                hooks.after_enc();
                match (tx_marker_opt, enc_res) {
                    (Some(marker), Ok(enc_bytes)) => match read_private_key_bytes(key_path) {
                        Ok(key_bytes) => {
                            let expected_enc = decode_sha256_hex(&marker.enc_sha256)?;
                            let expected_key = decode_sha256_hex(&marker.key_sha256)?;
                            let actual_enc = sha256_bytes_raw(&enc_bytes);
                            let actual_key = sha256_bytes_raw(key_bytes.as_slice());
                            let marker_enc_path = marker.decoded_enc_path()?;
                            let marker_key_path = marker.decoded_key_path()?;
                            let mut all_matched =
                                paths_refer_to_same_target(&marker_enc_path, enc_path)
                                    .unwrap_or(false)
                                    && paths_refer_to_same_target(&marker_key_path, key_path)
                                        .unwrap_or(false)
                                    && bool::from(actual_enc.ct_eq(&expected_enc))
                                    && bool::from(actual_key.ct_eq(&expected_key));
                            // [R12-NS-M6 + R13-H4] If this marker covers a 3-file bundle
                            // compatibility rotation, strictly bind its summary path to the
                            // caller-supplied `summary_path` (NEVER read/hash arbitrary paths
                            // outside the caller's request!) and verify its digest.
                            if all_matched && marker.has_summary_target() {
                                let marker_sum_path = marker.decoded_summary_path()?;
                                if let (Some(sum_hex), Some(m_sum)) =
                                    (marker.summary_sha256.as_deref(), marker_sum_path.as_ref())
                                    && paths_refer_to_same_target(m_sum, summary_path)
                                        .unwrap_or(false)
                                {
                                    let expected_sum = decode_sha256_hex(sum_hex)?;
                                    match read_bounded_regular_file_nofollow(
                                        summary_path,
                                        MAX_GEN_SUMMARY_FILE_BYTES,
                                    ) {
                                        Ok(locked_sum_bytes) => {
                                            let actual_sum = sha256_bytes_raw(&locked_sum_bytes);
                                            if bool::from(actual_sum.ct_eq(&expected_sum)) {
                                                effective_summary_bytes = Some(locked_sum_bytes);
                                            } else {
                                                all_matched = false;
                                            }
                                        }
                                        Err(_) => all_matched = false,
                                    }
                                } else {
                                    all_matched = false;
                                }
                            }
                            if all_matched {
                                Ok((enc_bytes, key_bytes))
                            } else {
                                Err(anyhow!(
                                    "interrupted standalone audit rotation detected via {}: \
                                     bundle/audit files at ({}, {}) do not match committed \
                                     transaction digests (refusing to read potentially mismatched files)",
                                    audit_tx_path
                                        .as_deref()
                                        .unwrap_or_else(|| Path::new(".tx.json"))
                                        .display(),
                                    enc_path.display(),
                                    key_path.display()
                                ))
                            }
                        }
                        Err(key_err) => Err(key_err).with_context(|| {
                            format!(
                                "interrupted standalone audit rotation detected via {} while reading {}",
                                audit_tx_path
                                    .as_deref()
                                    .unwrap_or_else(|| Path::new(".tx.json"))
                                    .display(),
                                key_path.display()
                            )
                        }),
                    },
                    (Some(_), Err(enc_err)) => Err(enc_err).with_context(|| {
                        format!(
                            "interrupted standalone audit rotation detected via {} while reading {}",
                            audit_tx_path
                                .as_deref()
                                .unwrap_or_else(|| Path::new(".tx.json"))
                                .display(),
                            enc_path.display()
                        )
                    }),
                    (None, Ok(enc_bytes)) => {
                        read_private_key_bytes(key_path).map(|key_bytes| (enc_bytes, key_bytes))
                    }
                    (None, Err(err)) => Err(err),
                }
            }
        };
        drop(audit_shared_lock);

        if use_audit_lock && !had_audit_lock && attempt < 2 {
            let recheck_lock_path = standalone_audit_lock_path(enc_path).ok();
            let recheck_tx_path = standalone_audit_tx_path(enc_path).ok();
            if audit_lock_path.as_deref().is_some_and(sidecar_appeared)
                || recheck_lock_path.as_deref().is_some_and(sidecar_appeared)
                || audit_tx_path.as_deref().is_some_and(sidecar_appeared)
                || recheck_tx_path.as_deref().is_some_and(sidecar_appeared)
            {
                continue;
            }
        }

        let (enc_bytes, key_bytes) = pair_res?;
        return Ok(LockedGenerationBundle {
            summary_path: summary_path.to_path_buf(),
            enc_path: enc_path.to_path_buf(),
            key_path: key_path.to_path_buf(),
            summary_bytes: effective_summary_bytes.unwrap_or(summary_bytes),
            enc_bytes,
            key_bytes,
        });
    }

    bail!(
        "standalone audit lock state for {} raced too many times while reading direct bundle",
        enc_path.display()
    )
}

fn read_direct_summary_receipt(
    summary_path: &Path,
    hooks: &mut ReadHooks,
) -> Result<(PathBuf, Vec<u8>)> {
    let res = read_bounded_regular_file_nofollow(summary_path, MAX_GEN_SUMMARY_FILE_BYTES)
        .with_context(|| format!("failed to read summary receipt {}", summary_path.display()))
        .map(|summary_bytes| (summary_path.to_path_buf(), summary_bytes));
    hooks.after_summary();
    res
}

fn sidecar_appeared(path: &Path) -> bool {
    !matches!(fs::symlink_metadata(path), Err(err) if err.kind() == io::ErrorKind::NotFound)
}

fn manifest_matches_requested_bundle(
    manifest: &BundleGenerationManifest,
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
) -> Result<bool> {
    let (sum_dir, sum_name) = split_canonical_parent_and_name(summary_path)?;
    let (enc_dir, enc_name) = split_canonical_parent_and_name(enc_path)?;
    let (key_dir, key_name) = split_canonical_parent_and_name(key_path)?;

    if !dirs_match_platform(&sum_dir, &enc_dir) || !dirs_match_platform(&sum_dir, &key_dir) {
        return Ok(false);
    }

    let Some(expected_sum) = manifest.summary_file_name.as_deref() else {
        return Ok(false);
    };
    if !is_safe_manifest_entry_basename(expected_sum)
        || !sum_name
            .as_deref()
            .and_then(|n| n.to_str())
            .is_some_and(|n| names_match_in_dir(&sum_dir, n, expected_sum))
    {
        return Ok(false);
    }
    if let Some(expected_enc) = manifest.enc_file_name.as_deref()
        && (!is_safe_manifest_entry_basename(expected_enc)
            || !enc_name
                .as_deref()
                .and_then(|n| n.to_str())
                .is_some_and(|n| names_match_in_dir(&enc_dir, n, expected_enc)))
    {
        return Ok(false);
    }
    if let Some(expected_key) = manifest.key_file_name.as_deref()
        && (!is_safe_manifest_entry_basename(expected_key)
            || !key_name
                .as_deref()
                .and_then(|n| n.to_str())
                .is_some_and(|n| names_match_in_dir(&key_dir, n, expected_key)))
    {
        return Ok(false);
    }

    Ok(true)
}

fn manifest_matches_requested_summary(
    manifest: &BundleGenerationManifest,
    summary_path: &Path,
) -> Result<bool> {
    let (sum_dir, sum_name) = split_canonical_parent_and_name(summary_path)?;
    let Some(expected_sum) = manifest.summary_file_name.as_deref() else {
        return Ok(false);
    };
    if !sum_name
        .as_deref()
        .and_then(|n| n.to_str())
        .is_some_and(|n| names_match_in_dir(&sum_dir, n, expected_sum))
    {
        return Ok(false);
    }
    Ok(true)
}

/// Select a generation under its shared lock. Only retry a missing generation
/// when the manifest rotated. Direct bundle reads acquire a different lock,
/// so the generation lock must be released before entering that fallback.
fn with_generation<T>(
    summary_path: &Path,
    audit_paths: Option<(&Path, &Path)>,
    mut direct: impl FnMut(bool) -> Result<T>,
    read: impl Fn(&VerifiedGenDir, &BundleGenerationManifest) -> GenVerifyOutcome<T>,
) -> Result<T> {
    let summary_dir = match summary_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };

    for race_attempt in 0..3usize {
        let Ok((stem, manifest_path, lock_path)) = bundle_stem_and_sidecar_paths(summary_path)
        else {
            return direct(false);
        };

        // [R8-NS-M3 + R10-NS-M10] If the sidecar bundle lock already exists (or a valid regular
        // manifest file sits beside `summary_path`), acquire a shared lock BEFORE reading the
        // manifest so any active publisher finishes first and no concurrent publisher can delete
        // the resolved generation while we verify and read all three files.
        let (shared_lock, attempted_lock_acquire) =
            match acquire_bundle_flock_shared(&lock_path, false)? {
                Some(lock) => (Some(lock), true),
                None => match fs::symlink_metadata(&manifest_path) {
                    Ok(meta) if !meta.file_type().is_symlink() && meta.file_type().is_file() => {
                        (acquire_bundle_flock_shared(&lock_path, true)?, true)
                    }
                    _ => (None, false),
                },
            };

        match fs::symlink_metadata(&manifest_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to read symlinked bundle generation manifest: {}",
                        manifest_path.display()
                    );
                }
                if !meta.file_type().is_file() {
                    bail!(
                        "bundle generation manifest is not a regular file: {}",
                        manifest_path.display()
                    );
                }
                // [R9-NS-M3] If the manifest appeared between our lock probe and stat, retry so
                // we acquire the shared lock before reading the manifest and generation files.
                if shared_lock.is_none() && !attempted_lock_acquire {
                    continue;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                // [R11-NS-M7] Release any held bundle summary lock BEFORE falling back to
                // `read_direct_bundle` (which may acquire `.{enc_name}.lock`) so readers
                // NEVER hold two sidecar locks simultaneously.
                let had_shared_lock = shared_lock.is_some();
                if audit_paths.is_some() {
                    drop(shared_lock);
                }
                let direct_res = direct(false);
                // [R9-NS-M3] After an unlocked direct read (whether `Ok` with potentially torn
                // files or `Err`), recheck whether a first publisher created the lockfile or
                // manifest concurrently; if either appeared, retry under shared lock.
                if race_attempt < 2 && (audit_paths.is_some() || !had_shared_lock) {
                    let (recheck_manifest, recheck_lock) =
                        match bundle_stem_and_sidecar_paths(summary_path) {
                            Ok((_, mp, lp)) => (mp, lp),
                            Err(_) => (manifest_path.clone(), lock_path.clone()),
                        };
                    if sidecar_appeared(&manifest_path)
                        || sidecar_appeared(&recheck_manifest)
                        || (!had_shared_lock
                            && (sidecar_appeared(&lock_path) || sidecar_appeared(&recheck_lock)))
                    {
                        continue;
                    }
                }
                return direct_res;
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to stat bundle generation manifest {}",
                        manifest_path.display()
                    )
                });
            }
        }

        let _shared_lock_guard = shared_lock;
        for attempt in 0..3usize {
            let raw =
                read_bounded_regular_file_nofollow(&manifest_path, MAX_BUNDLE_GEN_MANIFEST_BYTES)
                    .with_context(|| {
                        format!(
                            "failed to read bundle generation manifest {}",
                            manifest_path.display()
                        )
                    })?;
            let manifest: BundleGenerationManifest =
                serde_json::from_slice(&raw).with_context(|| {
                    format!(
                        "failed to parse bundle generation manifest JSON at {}",
                        manifest_path.display()
                    )
                })?;

            let matches = match audit_paths {
                Some((enc, key)) => {
                    manifest_matches_requested_bundle(&manifest, summary_path, enc, key)?
                }
                None => manifest_matches_requested_summary(&manifest, summary_path)?,
            };
            if !matches {
                if audit_paths.is_some() {
                    drop(_shared_lock_guard);
                }
                return direct(true);
            }

            if manifest.version != BUNDLE_GEN_MANIFEST_VERSION {
                bail!(
                    "unsupported bundle generation manifest version {} at {} (expected {BUNDLE_GEN_MANIFEST_VERSION})",
                    manifest.version,
                    manifest_path.display()
                );
            }
            if !is_valid_gen_dir_name(&manifest.generation_dir, &stem) {
                bail!(
                    "invalid generation_dir {:?} in bundle generation manifest {}",
                    manifest.generation_dir,
                    manifest_path.display()
                );
            }

            let gen_dir = summary_dir.join(&manifest.generation_dir);
            let read_result = match open_verified_gen_dir(&gen_dir) {
                GenVerifyOutcome::Ok(dir) => read(&dir, &manifest),
                GenVerifyOutcome::NotFound(e) => GenVerifyOutcome::NotFound(e),
                GenVerifyOutcome::Fatal(e) => return Err(e),
            };
            match read_result {
                GenVerifyOutcome::Ok(bundle) => return Ok(bundle),
                GenVerifyOutcome::Fatal(err) => return Err(err),
                GenVerifyOutcome::NotFound(err) => {
                    if attempt < 2
                        && let Ok(re_raw) = read_bounded_regular_file_nofollow(
                            &manifest_path,
                            MAX_BUNDLE_GEN_MANIFEST_BYTES,
                        )
                        && let Ok(re_manifest) =
                            serde_json::from_slice::<BundleGenerationManifest>(&re_raw)
                        && re_manifest.generation_dir != manifest.generation_dir
                    {
                        continue;
                    }
                    return Err(err);
                }
            }
        }

        bail!(
            "bundle generation manifest {} rotated too many times while reading generation",
            manifest_path.display()
        );
    }

    bail!(
        "bundle sidecar state for {} raced too many times while acquiring shared lock",
        summary_path.display()
    )
}

fn read_generation_summary(
    dir: &VerifiedGenDir,
    manifest: &BundleGenerationManifest,
) -> GenVerifyOutcome<Vec<u8>> {
    read_and_verify_gen_file_bytes(
        dir,
        GEN_SUMMARY_FILENAME,
        &manifest.summary_sha384,
        MAX_GEN_SUMMARY_FILE_BYTES,
        "summary receipt",
    )
}

fn read_summary(summary: &Path, mut hooks: ReadHooks) -> Result<(PathBuf, Vec<u8>)> {
    with_generation(
        summary,
        None,
        |unrelated| {
            if unrelated {
                hooks.skip_summary();
            }
            read_direct_summary_receipt(summary, &mut hooks)
        },
        |dir, manifest| match read_generation_summary(dir, manifest) {
            GenVerifyOutcome::Ok(bytes) => {
                GenVerifyOutcome::Ok((dir.dir_path.join(GEN_SUMMARY_FILENAME), bytes))
            }
            GenVerifyOutcome::NotFound(e) => GenVerifyOutcome::NotFound(e),
            GenVerifyOutcome::Fatal(e) => GenVerifyOutcome::Fatal(e),
        },
    )
}

fn read_bundle(
    summary: &Path,
    enc: &Path,
    key: &Path,
    mut hooks: ReadHooks,
) -> Result<LockedGenerationBundle> {
    with_generation(
        summary,
        Some((enc, key)),
        |unrelated| {
            if unrelated {
                hooks.skip_summary();
            }
            read_direct_bundle(summary, enc, key, &mut hooks)
        },
        |dir, manifest| {
            let summary_bytes = match read_generation_summary(dir, manifest) {
                GenVerifyOutcome::Ok(b) => b,
                GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
                GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
            };
            let enc_bytes = match read_and_verify_gen_file_bytes(
                dir,
                GEN_ENC_FILENAME,
                &manifest.enc_sha384,
                MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES,
                "encrypted audit archive",
            ) {
                GenVerifyOutcome::Ok(b) => b,
                GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
                GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
            };
            let key_bytes = match read_and_verify_gen_key_bytes(
                dir,
                GEN_KEY_FILENAME,
                &manifest.key_sha384,
                MAX_AUDIT_KEY_FILE_BYTES,
                "audit archive key",
            ) {
                GenVerifyOutcome::Ok(b) => b,
                GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
                GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
            };
            GenVerifyOutcome::Ok(LockedGenerationBundle {
                summary_path: dir.dir_path.join(GEN_SUMMARY_FILENAME),
                enc_path: dir.dir_path.join(GEN_ENC_FILENAME),
                key_path: dir.dir_path.join(GEN_KEY_FILENAME),
                summary_bytes,
                enc_bytes,
                key_bytes,
            })
        },
    )
}

fn resolve_generation_bundle_paths_inner(
    summary: &Path,
    enc: &Path,
    key: &Path,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    with_generation(
        summary,
        Some((enc, key)),
        |_| Ok((summary.to_owned(), enc.to_owned(), key.to_owned())),
        |dir, manifest| {
            for (name, digest, cap, private, label) in [
                (
                    GEN_SUMMARY_FILENAME,
                    &manifest.summary_sha384,
                    MAX_GEN_SUMMARY_FILE_BYTES,
                    false,
                    "summary receipt",
                ),
                (
                    GEN_ENC_FILENAME,
                    &manifest.enc_sha384,
                    MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES,
                    false,
                    "encrypted audit archive",
                ),
                (
                    GEN_KEY_FILENAME,
                    &manifest.key_sha384,
                    MAX_AUDIT_KEY_FILE_BYTES,
                    true,
                    "audit archive key",
                ),
            ] {
                match stream_verify_gen_file_sha384(dir, name, digest, cap, private, label) {
                    GenVerifyOutcome::Ok(()) => {}
                    GenVerifyOutcome::NotFound(e) => return GenVerifyOutcome::NotFound(e),
                    GenVerifyOutcome::Fatal(e) => return GenVerifyOutcome::Fatal(e),
                }
            }
            GenVerifyOutcome::Ok((
                dir.dir_path.join(GEN_SUMMARY_FILENAME),
                dir.dir_path.join(GEN_ENC_FILENAME),
                dir.dir_path.join(GEN_KEY_FILENAME),
            ))
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn persist_summary_and_audit_bundle_atomic_inner(
    out_dir: &Path,
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
    summary_json: &[u8],
    encrypted_audit_bytes: &[u8],
    audit_key_bytes: &[u8],
    fault: GenerationFault,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = fault;
        let _ = (
            out_dir,
            enc_path,
            key_path,
            summary_json,
            encrypted_audit_bytes,
            audit_key_bytes,
        );
        Err(unsupported_non_unix_private_write_err(
            summary_path,
            "persist atomic summary and audit bundle",
        ))
    }

    #[cfg(unix)]
    {
    // [R9-NS-M10] Enforce the exact reader per-file byte limits BEFORE creating any directories,
    // lockfiles, or staging artifacts so publication can NEVER retire a readable generation in
    // favor of one the verified readers would reject as oversized.
    if summary_json.len() > MAX_GEN_SUMMARY_FILE_BYTES {
        bail!(
            "summary receipt size ({} bytes) exceeds maximum allowed ({MAX_GEN_SUMMARY_FILE_BYTES} bytes)",
            summary_json.len()
        );
    }
    if encrypted_audit_bytes.len() > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit archive size ({} bytes) exceeds maximum allowed ({MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES} bytes)",
            encrypted_audit_bytes.len()
        );
    }
    if audit_key_bytes.len() > MAX_AUDIT_KEY_FILE_BYTES {
        bail!(
            "audit archive key size ({} bytes) exceeds maximum allowed ({MAX_AUDIT_KEY_FILE_BYTES} bytes)",
            audit_key_bytes.len()
        );
    }

    // [R9-NS-L1] Require valid UTF-8 basenames for ALL three bundle paths BEFORE touching disk so
    // `enc_file_name` / `key_file_name` can NEVER be stored as `None` wildcards in the manifest.
    let summary_basename = summary_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow!(
                "summary receipt path {} does not have a valid UTF-8 file name",
                summary_path.display()
            )
        })?
        .to_string();
    let enc_basename = enc_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow!(
                "encrypted audit archive path {} does not have a valid UTF-8 file name",
                enc_path.display()
            )
        })?
        .to_string();
    let key_basename = key_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow!(
                "audit archive key path {} does not have a valid UTF-8 file name",
                key_path.display()
            )
        })?
        .to_string();
    // [R14-M8] Validate all three manifest-recorded basenames with the exact same platform-aware
    // validator used by `collect_bundle_protected_paths` so publication can NEVER record a
    // basename that verification output-collision protection would drop.
    for &(basename, label) in &[
        (summary_basename.as_str(), "summary receipt"),
        (enc_basename.as_str(), "encrypted audit archive"),
        (key_basename.as_str(), "audit archive key"),
    ] {
        if !is_safe_manifest_entry_basename(basename) {
            bail!(
                "refusing to publish {label} with unsafe manifest entry basename {:?}",
                basename
            );
        }
    }

    let files: [(&Path, &[u8], &str); 3] = [
        (enc_path, encrypted_audit_bytes, "encrypted audit archive"),
        (key_path, audit_key_bytes, "audit archive key"),
        (summary_path, summary_json, "summary receipt"),
    ];
    for i in 0..files.len() {
        for j in (i + 1)..files.len() {
            if paths_refer_to_same_target(files[i].0, files[j].0)? {
                bail!(
                    "{} path and {} path must be distinct: {} vs {}",
                    files[i].2,
                    files[j].2,
                    files[i].0.display(),
                    files[j].0.display()
                );
            }
        }
    }
    for &(path, _, label) in &files {
        validate_private_write_target(path, label)?;
    }

    // [R8-NS-M12 + R9-NS-M9] Require all three bundle paths to share the same parent directory by
    // filesystem identity (or exact unresolved suffix) so the published generation manifest ALWAYS
    // matches the requested bundle layout and split bundles are rejected even on case-sensitive
    // macOS APFS volumes.
    let (sum_parent, _) = split_canonical_parent_and_name(summary_path)?;
    let (enc_parent, _) = split_canonical_parent_and_name(enc_path)?;
    let (key_parent, _) = split_canonical_parent_and_name(key_path)?;
    if !dirs_match_platform(&sum_parent, &enc_parent)
        || !dirs_match_platform(&sum_parent, &key_parent)
    {
        bail!(
            "atomic summary/audit bundle requires summary_path, enc_path, and key_path to share the same parent directory \
             (summary parent={}, enc parent={}, key parent={})",
            sum_parent.display(),
            enc_parent.display(),
            key_parent.display()
        );
    }

    let (stem, manifest_path, lock_path) = bundle_stem_and_sidecar_paths(summary_path)?;
    let enc_lock_path = standalone_audit_lock_path(enc_path)?;
    let enc_tx_path = standalone_audit_tx_path(enc_path)?;

    // [R9-NS-M7 + R11-NS-M7/M8] Reject any bundle destination colliding with ANY internal sidecar
    // (generation manifest, generation lock, standalone ciphertext lock, or standalone tx marker)
    // AND reject cross-purpose sidecar collisions BEFORE creating any directories or lockfiles.
    for &(target_path, _, target_label) in &files {
        for &(sidecar_path, sidecar_label) in &[
            (manifest_path.as_path(), "bundle generation manifest"),
            (lock_path.as_path(), "bundle generation lock"),
            (enc_lock_path.as_path(), "standalone audit lock"),
            (enc_tx_path.as_path(), "standalone audit transaction marker"),
        ] {
            if paths_refer_to_same_target(target_path, sidecar_path)? {
                bail!(
                    "{target_label} path {} collides with internal {sidecar_label} sidecar path {}",
                    target_path.display(),
                    sidecar_path.display()
                );
            }
        }
    }
    for &(a_path, a_label, b_path, b_label) in &[
        (
            manifest_path.as_path(),
            "bundle generation manifest",
            enc_lock_path.as_path(),
            "standalone audit lock",
        ),
        (
            manifest_path.as_path(),
            "bundle generation manifest",
            enc_tx_path.as_path(),
            "standalone audit transaction marker",
        ),
        (
            lock_path.as_path(),
            "bundle generation lock",
            enc_tx_path.as_path(),
            "standalone audit transaction marker",
        ),
    ] {
        if paths_refer_to_same_target(a_path, b_path)? {
            bail!(
                "internal {a_label} path {} collides with internal {b_label} sidecar path {}",
                a_path.display(),
                b_path.display()
            );
        }
    }

    let out_dir_eff = if out_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        out_dir
    };
    let manifest_dir = match summary_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let enc_dir_raw = match enc_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    // [R9-NS-M5] Establish containing-parent durability barriers for all newly created (and retried)
    // private output directory components before writing any bundle artifacts.
    create_dir_all_private_durable(out_dir_eff).with_context(|| {
        format!(
            "failed to durably create private output directory {}",
            out_dir_eff.display()
        )
    })?;
    if manifest_dir != out_dir_eff {
        create_dir_all_private_durable(manifest_dir).with_context(|| {
            format!(
                "failed to durably create private output directory {}",
                manifest_dir.display()
            )
        })?;
    }

    // 1. [R7-N-H2 + R8-NS-M3 + R11-NS-M7 + R12-NS-M3] Open and validate BOTH `.<stem>.gen.lock`
    //    AND `.{enc_name}.lock` FIRST, sort and deduplicate by actual opened `(st_dev, st_ino)`
    //    (defeating APFS normalization self-deadlock), acquire exclusive `flock(LOCK_EX)` in
    //    ascending `(st_dev, st_ino)` order, AND re-verify that NO publication destination or
    //    cross-purpose sidecar aliases any held lock inode!
    let bundle_locks =
        acquire_bundle_flocks_ordered(&[lock_path.as_path(), enc_lock_path.as_path()])?;
    ensure_paths_do_not_alias_held_locks(
        &[
            (enc_path, "encrypted audit archive"),
            (key_path, "audit archive key"),
            (summary_path, "summary receipt"),
            (manifest_path.as_path(), "bundle generation manifest"),
            (enc_tx_path.as_path(), "standalone audit transaction marker"),
        ],
        &bundle_locks,
    )?;

    // [R11-NS-M8 + R12-NS-M6] Recover any interrupted standalone OR 3-file bundle compatibility
    // transaction before inspecting or updating top-level compatibility files.
    recover_stale_standalone_audit_tx(
        &enc_tx_path,
        enc_dir_raw,
        enc_path,
        key_path,
        Some(summary_path),
    )?;

    // [R8-NS-M5 + R9-NS-M8 + R10-NS-M4] Under exclusive lock, inspect any pre-existing manifest
    // BEFORE staging:
    // - Treat ONLY `io::ErrorKind::NotFound` as absent; propagate ALL stat, symlink, non-regular,
    //   read, size-limit, or JSON parse errors so an unreadable/corrupt manifest owned by another
    //   summary can NEVER be silently treated as `None` and overwritten.
    // - Refuse to overwrite a manifest already owned by a DIFFERENT `summary_file_name` (e.g.
    //   `run.json` vs `run.summary.receipt.json` colliding on stem `run`) or missing an owner.
    // - Record the superseded generation directory for safe post-commit cleanup ONLY when the
    //   previous manifest's version, bundle identity, and exact canonical directory name match.
    let existing_manifest: Option<BundleGenerationManifest> =
        match fs::symlink_metadata(&manifest_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to overwrite symlinked bundle generation manifest: {}",
                        manifest_path.display()
                    );
                }
                if !meta.file_type().is_file() {
                    bail!(
                        "refusing to overwrite non-regular bundle generation manifest: {}",
                        manifest_path.display()
                    );
                }
                let raw = read_bounded_regular_file_nofollow(
                    &manifest_path,
                    MAX_BUNDLE_GEN_MANIFEST_BYTES,
                )
                .with_context(|| {
                    format!(
                        "failed to read existing bundle generation manifest {} before publication",
                        manifest_path.display()
                    )
                })?;
                let parsed: BundleGenerationManifest =
                    serde_json::from_slice(&raw).with_context(|| {
                        format!(
                            "failed to parse existing bundle generation manifest JSON at {} before publication",
                            manifest_path.display()
                        )
                    })?;
                Some(parsed)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to stat existing bundle generation manifest {}",
                        manifest_path.display()
                    )
                });
            }
        };

    if let Some(ref existing) = existing_manifest {
        match existing.summary_file_name.as_deref() {
            Some(existing_summary_name)
                if names_match_in_dir(manifest_dir, existing_summary_name, &summary_basename) => {}
            Some(existing_summary_name) => {
                bail!(
                    "bundle generation manifest {} is already owned by summary receipt {:?}; \
                     refusing to overwrite it with colliding summary receipt {:?}",
                    manifest_path.display(),
                    existing_summary_name,
                    summary_basename
                );
            }
            None => {
                bail!(
                    "bundle generation manifest {} has no recorded summary_file_name owner; \
                     refusing to overwrite ambiguous manifest with {:?}",
                    manifest_path.display(),
                    summary_basename
                );
            }
        }
    }

    let previous_gen_dir_name: Option<String> = existing_manifest
        .as_ref()
        .filter(|m| {
            m.version == BUNDLE_GEN_MANIFEST_VERSION
                && m.summary_file_name.is_some()
                && m.enc_file_name.is_some()
                && m.key_file_name.is_some()
                && is_valid_gen_dir_name(&m.generation_dir, &stem)
                && manifest_matches_requested_bundle(m, summary_path, enc_path, key_path)
                    .unwrap_or(false)
        })
        .map(|m| m.generation_dir.clone());

    // 2. [R15-M6] Pre-choose the immutable generation directory name and record it inside the
    //    durable synced `.{enc_name}.tx.json` marker (`phase = Preparing`, `pending_gen_dir`)
    //    BEFORE creating `gen_dir_path` or writing plaintext `audit.key` inside it! That way a
    //    crash (`SIGKILL`) at ANY instant after `audit.key` hits disk is always discovered and
    //    cleaned up by `recover_stale_standalone_audit_tx`.
    let gen_dir_name = generate_immutable_gen_dir_name(&stem)?;
    let manifest_parent_dir =
        open_verified_parent_dir_no_acl(manifest_dir, "bundle generation manifest")?;
    let tx_parent_path = enc_tx_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(enc_dir_raw);
    let tx_parent_dir =
        open_verified_parent_dir_no_acl(tx_parent_path, "standalone audit transaction marker")?;
    let c_tx_name = {
        use std::os::unix::ffi::OsStrExt as _;
        let tx_fname = enc_tx_path.file_name().ok_or_else(|| {
            anyhow!(
                "standalone audit transaction marker path {} has no file name",
                enc_tx_path.display()
            )
        })?;
        CString::new(tx_fname.as_bytes()).map_err(|_| {
            anyhow!(
                "standalone audit transaction marker name contains NUL byte: {}",
                enc_tx_path.display()
            )
        })?
    };
    let canon_target = |target: &Path| -> Result<PathBuf> {
        let (p, n) = split_canonical_parent_and_name(target)?;
        Ok(match n {
            Some(name) => p.join(name),
            None => p,
        })
    };
    let canon_enc = canon_target(enc_path)?;
    let canon_key = canon_target(key_path)?;
    let canon_sum = canon_target(summary_path)?;
    let prep_gen_marker = StandaloneAuditTxMarker {
        version: STANDALONE_AUDIT_TX_VERSION,
        phase: StandaloneTxPhase::Preparing,
        enc_path: canon_enc.to_string_lossy().into_owned(),
        key_path: canon_key.to_string_lossy().into_owned(),
        enc_path_hex: Some(encode_path_bytes_hex(&canon_enc)),
        key_path_hex: Some(encode_path_bytes_hex(&canon_key)),
        enc_sha256: sha256_bytes_hex(encrypted_audit_bytes),
        key_sha256: sha256_bytes_hex(audit_key_bytes),
        had_prev_enc: false,
        had_prev_key: false,
        summary_path: Some(canon_sum.to_string_lossy().into_owned()),
        summary_path_hex: Some(encode_path_bytes_hex(&canon_sum)),
        summary_sha256: Some(sha256_bytes_hex(summary_json)),
        had_prev_summary: Some(false),
        backup_summary_file: None,
        prev_summary_sha256: None,
        backup_dir_name: None,
        backup_enc_file: None,
        backup_key_file: None,
        prev_enc_sha256: None,
        prev_key_sha256: None,
        staged_enc_file: None,
        staged_key_file: None,
        staged_summary_file: None,
        restore_enc_file: None,
        restore_key_file: None,
        restore_summary_file: None,
        pending_gen_dir: Some(gen_dir_name.clone()),
        superseded_gen_dir: previous_gen_dir_name.clone(),
    };
    match write_standalone_tx_marker_in_pinned_dir(
        &tx_parent_dir,
        tx_parent_path,
        &c_tx_name,
        &enc_tx_path,
        &prep_gen_marker,
        false,
    )? {
        StagedCommitOutcome::Committed => {}
        StagedCommitOutcome::PreRenameErr(err) | StagedCommitOutcome::PostRenameSyncErr(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to durably record pending bundle generation {} in {}",
                    gen_dir_name,
                    enc_tx_path.display()
                )
            });
        }
    }

    let cleanup_unpublished_gen_and_tx = || {
        // Only retire `.tx.json` if `gen_dir_name` and its containing dir fsync were durable;
        // otherwise leave `.tx.json` (`Preparing`) on disk so crash recovery retries cleanup!
        if remove_known_gen_dir_in_pinned_parent_durable(
            &manifest_parent_dir,
            manifest_dir,
            &gen_dir_name,
            "output directory (unpublished generation cleanup)",
        )
        .is_ok()
        {
            let _ = unlink_verified_tx_marker_in_pinned_dir(
                &tx_parent_dir,
                tx_parent_path,
                &c_tx_name,
                &enc_tx_path,
                None,
            );
        }
    };

    let gen_dir_path = match create_named_private_immutable_gen_dir(manifest_dir, &gen_dir_name) {
        Ok(p) => p,
        Err(err) => {
            cleanup_unpublished_gen_and_tx();
            return Err(err);
        }
    };
    let populate_res: Result<()> = (|| {
        write_new_private_file_synced(
            &gen_dir_path.join(GEN_SUMMARY_FILENAME),
            summary_json,
            "summary receipt",
        )?;
        write_new_private_file_synced(
            &gen_dir_path.join(GEN_ENC_FILENAME),
            encrypted_audit_bytes,
            "encrypted audit archive",
        )?;
        write_new_private_file_synced(
            &gen_dir_path.join(GEN_KEY_FILENAME),
            audit_key_bytes,
            "audit archive key",
        )?;
        sync_directory(&gen_dir_path, "immutable bundle generation directory")?;
        sync_directory(manifest_dir, "output directory (immutable generation dir)")?;
        Ok(())
    })();
    if let Err(err) = populate_res {
        cleanup_unpublished_gen_and_tx();
        return Err(err);
    }

    #[cfg(test)]
    if fault == GenerationFault::SimulateSigkillAfterGenDirBeforeManifest {
        // Simulate hard `SIGKILL` right after syncing the unpublished generation directory
        // (containing plaintext `audit.key`) and BEFORE publishing the manifest!
        // `.tx.json` (`Preparing`, `pending_gen_dir`) stays on disk for crash recovery.
        bail!("simulated SIGKILL after populating unpublished generation directory before manifest publish");
    }

    // 3. Atomically publish ONE manifest file (`temp -> fsync -> single rename -> fsync(manifest_dir)`).
    //    [R8-NS-M2] Distinguish pre-rename failures (safe to clean up `gen_dir_path` + `.tx.json`)
    //    from post-rename parent `fsync` failures (indeterminate durability where `manifest_path`
    //    ALREADY names `gen_dir_path` — retain BOTH generations and `.tx.json` so readers never
    //    observe a dangling manifest and subsequent recovery cleans up safely!).
    let manifest = BundleGenerationManifest {
        version: BUNDLE_GEN_MANIFEST_VERSION,
        generation_dir: gen_dir_name.clone(),
        summary_sha384: hex::encode(sha384_bytes(summary_json)),
        enc_sha384: hex::encode(sha384_bytes(encrypted_audit_bytes)),
        key_sha384: hex::encode(sha384_bytes(audit_key_bytes)),
        summary_file_name: Some(summary_basename),
        enc_file_name: Some(enc_basename),
        key_file_name: Some(key_basename),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .context("serialize bundle generation manifest JSON")?;
    if manifest_bytes.len() > MAX_BUNDLE_GEN_MANIFEST_BYTES {
        cleanup_unpublished_gen_and_tx();
        bail!(
            "bundle generation manifest size ({} bytes) exceeds maximum allowed ({MAX_BUNDLE_GEN_MANIFEST_BYTES} bytes)",
            manifest_bytes.len()
        );
    }
    let staged_manifest = match stage_private_temp_file(
        &manifest_path,
        &manifest_bytes,
        "bundle generation manifest",
    ) {
        Ok(staged) => staged,
        Err(err) => {
            cleanup_unpublished_gen_and_tx();
            return Err(err);
        }
    };
    #[cfg(test)]
    if fault == GenerationFault::FailManifestPreRename {
        drop(staged_manifest);
        cleanup_unpublished_gen_and_tx();
        bail!("injected pre-rename manifest publication failure");
    }
    match staged_manifest.commit_detailed(
        &manifest_path,
        "bundle generation manifest",
        #[cfg(test)]
        (fault == GenerationFault::FailManifestPostRenameSync),
    ) {
        StagedCommitOutcome::Committed => {}
        StagedCommitOutcome::PreRenameErr(err) => {
            cleanup_unpublished_gen_and_tx();
            return Err(err);
        }
        StagedCommitOutcome::PostRenameSyncErr(err) => {
            return Err(err).with_context(|| {
                format!(
                    "bundle generation manifest rename succeeded at {} (pointing to {}), \
                     but post-rename parent directory fsync failed; retaining both generations",
                    manifest_path.display(),
                    gen_dir_path.display()
                )
            });
        }
    }

    let superseded_for_tx: Option<(&Path, &str)> = previous_gen_dir_name
        .as_deref()
        .filter(|old| *old != gen_dir_name.as_str())
        .map(|old| (manifest_dir, old));

    // [R12-NS-M3] Re-verify NO compatibility publication destination aliases the freshly published
    // generation manifest inode (defeating initially-absent APFS Unicode normalization aliases).
    if let Err(err) = ensure_targets_do_not_alias_existing_sidecar(
        &files,
        &manifest_path,
        "bundle generation manifest",
    ) {
        let superseded_cleaned = match superseded_for_tx {
            Some((mdir, old_name)) => remove_known_gen_dir_in_pinned_parent_durable(
                &manifest_parent_dir,
                mdir,
                old_name,
                "output directory (post-manifest alias error superseded cleanup)",
            )
            .is_ok(),
            None => true,
        };
        if superseded_cleaned {
            let _ = unlink_verified_tx_marker_in_pinned_dir(
                &tx_parent_dir,
                tx_parent_path,
                &c_tx_name,
                &enc_tx_path,
                None,
            );
        }
        return Err(err);
    }

    // 4. [R12-NS-M6 + R15-M6] Update compatibility top-level paths (`enc_path`, `key_path`,
    //    `summary_path`) with backup/rollback, crash-safe 3-target `.{enc_name}.tx.json` marker
    //    covering ALL THREE files AND tracking `superseded_gen_dir` so BOTH backup copies AND the
    //    superseded generation directory are durably deleted BEFORE retiring `.tx.json`!
    commit_generation_files_atomic_with_tx(
        out_dir_eff,
        &files,
        Some(StandaloneTxContext {
            tx_path: &enc_tx_path,
            enc_idx: 0,
            key_idx: 1,
            summary_idx: Some(2),
            superseded_gen_dir: superseded_for_tx,
        }),
        fault,
    )?;

    Ok(())
    }
}

#[cfg(all(test, unix))]
fn create_private_backup_dir_with_perms_hook<F>(out_dir: &Path, set_perms_fn: F) -> Result<PathBuf>
where
    F: FnOnce(&fs::File) -> io::Result<()>,
{
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow!("OS CSPRNG failed for backup generation directory"))?;
    let dir_name = format!(
        ".conn-backup-{}-{}",
        std::process::id(),
        hex::encode(nonce)
    );
    create_private_subdir_at_parent_with_hook(
        out_dir,
        &dir_name,
        "backup generation directory",
        set_perms_fn,
    )
}

#[cfg(test)]
fn create_private_backup_dir(out_dir: &Path) -> Result<PathBuf> {
    #[cfg(not(unix))]
    {
        Err(unsupported_non_unix_private_write_err(
            out_dir,
            "create private backup directory",
        ))
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        create_private_backup_dir_with_perms_hook(out_dir, |dir_file| {
            dir_file.set_permissions(fs::Permissions::from_mode(0o700))
        })
    }
}

/// [R14-H3 + R15-M6] Creates a pre-named private `0o700` backup generation directory directly
/// inside an ALREADY-PINNED `backup_parent_file` descriptor without reopening the parent pathname.
#[cfg(unix)]
fn create_named_private_backup_dir_in_pinned_parent(
    backup_parent_file: &fs::File,
    backup_parent_path: &Path,
    dir_name: &str,
) -> Result<(fs::File, PathBuf)> {
    use std::os::unix::fs::PermissionsExt as _;

    create_private_subdir_in_pinned_dir_with_hook(
        backup_parent_file,
        backup_parent_path,
        dir_name,
        "backup generation directory",
        |dir_file| dir_file.set_permissions(fs::Permissions::from_mode(0o700)),
    )
}

/// [R14-H3] Snapshots an existing regular file directly from pinned `src_dir_file` (`src_name`)
/// into pinned `backup_dir_file` (`bak_name`) via `linkat` (falling back to bounded `openat` +
/// `fchmod(0600)` + ACL clear + streaming copy + `sync_all`) and returns its verified SHA-256
/// digest, NEVER reopening any parent pathname!
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn backup_existing_file_in_pinned_dirs(
    src_dir_file: &fs::File,
    src_name: &std::ffi::CStr,
    src_display: &Path,
    backup_dir_file: &fs::File,
    bak_name: &std::ffi::CStr,
    bak_display: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<[u8; 32]> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::PermissionsExt as _;

    let src_dir_fd = src_dir_file.as_raw_fd();
    let bak_dir_fd = backup_dir_file.as_raw_fd();

    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `src_dir_fd` is open, `src_name` is NUL-terminated, `st` is writable.
    if unsafe {
        libc::fstatat(
            src_dir_fd,
            src_name.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return Err(io::Error::last_os_error()).with_context(|| {
            format!("failed to fstatat {label} at {}", src_display.display())
        });
    }
    if (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
        bail!("refusing to backup symlink {label}: {}", src_display.display());
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        bail!(
            "refusing to backup non-regular {label}: {}",
            src_display.display()
        );
    }

    // Fast path: hard-link directly between the two pinned directory descriptors.
    // SAFETY: both dirfds are open and both names are NUL-terminated.
    if unsafe { libc::linkat(src_dir_fd, src_name.as_ptr(), bak_dir_fd, bak_name.as_ptr(), 0) } == 0
    {
        let hash_res: Result<[u8; 32]> = (|| {
            // SAFETY: `bak_dir_fd` is open and `bak_name` is NUL-terminated.
            let fd = unsafe {
                libc::openat(
                    bak_dir_fd,
                    bak_name.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error()).with_context(|| {
                    format!(
                        "failed to open hard-linked backup of {label} at {}",
                        bak_display.display()
                    )
                });
            }
            // SAFETY: `fd` was returned by `openat` and is exclusively owned here.
            let mut f = unsafe { fs::File::from_raw_fd(fd) };
            let meta = f.metadata().with_context(|| {
                format!(
                    "failed to fstat hard-linked backup of {label} at {}",
                    bak_display.display()
                )
            })?;
            if !meta.file_type().is_file() {
                bail!("backup hard-link for {label} did not resolve to a regular file");
            }
            if meta.len() > max_bytes {
                bail!(
                    "backup {label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
                    src_display.display(),
                    meta.len()
                );
            }
            let mut hasher = Sha256::new();
            let mut total: u64 = 0;
            let mut buf = Zeroizing::new([0u8; 65_536]);
            loop {
                let remaining = max_bytes.saturating_sub(total);
                let to_read = usize::try_from(remaining.saturating_add(1))
                    .unwrap_or(buf.len())
                    .min(buf.len());
                match f.read(&mut buf[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => {
                        let n_u64 = n as u64;
                        if total.saturating_add(n_u64) > max_bytes {
                            bail!(
                                "backup {label} at {} exceeds maximum allowed size ({max_bytes} bytes)",
                                src_display.display()
                            );
                        }
                        hasher.update(&buf[..n]);
                        total += n_u64;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to hash hard-linked backup of {label} at {}",
                                bak_display.display()
                            )
                        });
                    }
                }
            }
            let digest: [u8; 32] = hasher.finalize().into();
            Ok(digest)
        })();
        if hash_res.is_err() {
            // SAFETY: `bak_dir_fd` is open and `bak_name` is NUL-terminated.
            unsafe {
                libc::unlinkat(bak_dir_fd, bak_name.as_ptr(), 0);
            }
        }
        return hash_res;
    }

    // Fallback: bounded copy directly between pinned directory descriptors (e.g., cross-device).
    // SAFETY: `src_dir_fd` is open and `src_name` is NUL-terminated.
    let src_fd = unsafe {
        libc::openat(
            src_dir_fd,
            src_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if src_fd < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("failed to open {label} at {}", src_display.display()));
    }
    // SAFETY: `src_fd` was returned by `openat` and is exclusively owned here.
    let mut src_file = unsafe { fs::File::from_raw_fd(src_fd) };
    let src_meta = src_file
        .metadata()
        .with_context(|| format!("failed to fstat {label} at {}", src_display.display()))?;
    if !src_meta.is_file() {
        bail!("{label} is not a regular file: {}", src_display.display());
    }
    if src_meta.len() > max_bytes {
        bail!(
            "{label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
            src_display.display(),
            src_meta.len()
        );
    }

    // SAFETY: `bak_dir_fd` is open, `bak_name` is NUL-terminated, mode is `c_uint`.
    let dst_fd = unsafe {
        libc::openat(
            bak_dir_fd,
            bak_name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if dst_fd < 0 {
        return Err(io::Error::last_os_error()).with_context(|| {
            format!(
                "failed to create private copy of {label} at {}",
                bak_display.display()
            )
        });
    }
    // SAFETY: `dst_fd` was returned by `openat` and is exclusively owned here.
    let mut dst_file = unsafe { fs::File::from_raw_fd(dst_fd) };

    let copy_res: Result<[u8; 32]> = (|| {
        dst_file
            .set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| {
                format!(
                    "failed to fchmod 0600 backup copy of {label} at {}",
                    bak_display.display()
                )
            })?;
        clear_and_verify_no_unsafe_acl_on_fd(dst_file.as_raw_fd(), bak_display, label, false)?;
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        let mut buf = Zeroizing::new([0u8; 65_536]);
        loop {
            let remaining = max_bytes.saturating_sub(total);
            let to_read = usize::try_from(remaining.saturating_add(1))
                .unwrap_or(buf.len())
                .min(buf.len());
            match src_file.read(&mut buf[..to_read]) {
                Ok(0) => break,
                Ok(n) => {
                    let n_u64 = n as u64;
                    if total.saturating_add(n_u64) > max_bytes {
                        bail!(
                            "{label} at {} exceeds maximum allowed size ({max_bytes} bytes) during backup copy",
                            src_display.display()
                        );
                    }
                    dst_file.write_all(&buf[..n]).with_context(|| {
                        format!(
                            "failed to copy {label} from {} to {}",
                            src_display.display(),
                            bak_display.display()
                        )
                    })?;
                    hasher.update(&buf[..n]);
                    total += n_u64;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to copy {label} from {} to {}",
                            src_display.display(),
                            bak_display.display()
                        )
                    });
                }
            }
        }
        dst_file.sync_all().with_context(|| {
            format!(
                "failed to fsync backup copy of {label} at {}",
                bak_display.display()
            )
        })?;
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(digest)
    })();
    drop(dst_file);
    if copy_res.is_err() {
        // SAFETY: `bak_dir_fd` is valid and `bak_name` is NUL-terminated.
        unsafe {
            libc::unlinkat(bak_dir_fd, bak_name.as_ptr(), 0);
        }
    }
    copy_res
}

/// [R14-H3] Restores a backed-up regular file directly from pinned `backup_dir_file` (`bak_name`)
/// [R14-H3 + R15-M4 + R15-M6] Restores a backed-up file directly from pinned `backup_dir_file`
/// (`bak_name`) into pinned `target_dir_file` (`dst_name`) using a pre-journaled `restore_name_str`
/// via `linkat`/`openat` + optional pre-mutation identity recheck + `renameat`, NEVER reopening
/// any parent pathname and NEVER creating an unjournaled restore temp filename!
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn restore_from_backup_in_pinned_dirs(
    backup_dir_file: &fs::File,
    bak_name: &std::ffi::CStr,
    bak_display: &Path,
    target_dir_file: &fs::File,
    dst_name: &std::ffi::CStr,
    target_display: &Path,
    restore_name_str: &str,
    expected_dst_inode: Option<Option<(u64, u64)>>,
    max_bytes: u64,
    label: &str,
) -> Result<()> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::PermissionsExt as _;

    let bak_dir_fd = backup_dir_file.as_raw_fd();
    let dst_dir_fd = target_dir_file.as_raw_fd();

    let verify_dst_identity = || -> Result<()> {
        if let Some(expected) = expected_dst_inode {
            let mut cur_st: libc::stat = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::fstatat(
                    dst_dir_fd,
                    dst_name.as_ptr(),
                    &mut cur_st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            match expected {
                Some((exp_dev, exp_ino)) => {
                    if rc != 0 {
                        let err = io::Error::last_os_error();
                        return Err(err).with_context(|| {
                            format!(
                                "destination {} ({label}) disappeared or became unreadable before restore",
                                target_display.display()
                            )
                        });
                    }
                    if (cur_st.st_mode & libc::S_IFMT) != libc::S_IFREG
                        || cur_st.st_dev as u64 != exp_dev
                        || cur_st.st_ino as u64 != exp_ino
                    {
                        bail!(
                            "destination {} ({label}) changed identity before restore (expected ({exp_dev}, {exp_ino}), found ({}, {}))",
                            target_display.display(),
                            cur_st.st_dev as u64,
                            cur_st.st_ino as u64
                        );
                    }
                }
                None => {
                    if rc == 0 {
                        bail!(
                            "destination {} ({label}) appeared unexpectedly before restore (expected absent)",
                            target_display.display()
                        );
                    }
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(libc::ENOENT) {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to verify absence of {} ({label}) before restore",
                                target_display.display()
                            )
                        });
                    }
                }
            }
        }
        Ok(())
    };

    verify_dst_identity()?;

    // [R12-NS-L1] If destination ALREADY points to the exact same regular inode as the backup,
    // skip hard-link + rename completely so POSIX same-inode rename cannot leave a temp link.
    let mut b_st: libc::stat = unsafe { std::mem::zeroed() };
    let mut t_st: libc::stat = unsafe { std::mem::zeroed() };
    let b_ok = unsafe {
        libc::fstatat(
            bak_dir_fd,
            bak_name.as_ptr(),
            &mut b_st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } == 0;
    let t_ok = unsafe {
        libc::fstatat(
            dst_dir_fd,
            dst_name.as_ptr(),
            &mut t_st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } == 0;
    if b_ok
        && t_ok
        && (b_st.st_mode & libc::S_IFMT) == libc::S_IFREG
        && (t_st.st_mode & libc::S_IFMT) == libc::S_IFREG
        && b_st.st_dev == t_st.st_dev
        && b_st.st_ino == t_st.st_ino
    {
        return Ok(());
    }

    if !is_valid_restore_tmp_name(restore_name_str) {
        bail!("invalid journaled restore temporary filename {restore_name_str:?} for {label}");
    }
    let c_restore = CString::new(restore_name_str)
        .map_err(|_| anyhow!("restore temporary filename contains NUL byte"))?;

    // If a prior interrupted rollback/recovery attempt left our journaled `c_restore` behind,
    // verify it is a safe private regular file owned by us before removing it for retry.
    let mut existing_r: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe {
        libc::fstatat(
            dst_dir_fd,
            c_restore.as_ptr(),
            &mut existing_r,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } == 0
    {
        let euid = unsafe { libc::geteuid() };
        let same_as_backup = b_ok
            && (b_st.st_mode & libc::S_IFMT) == libc::S_IFREG
            && existing_r.st_dev == b_st.st_dev
            && existing_r.st_ino == b_st.st_ino;
        if (existing_r.st_mode & libc::S_IFMT) != libc::S_IFREG
            || existing_r.st_uid != euid
            || (existing_r.st_mode & 0o7777) != 0o600
            || (existing_r.st_nlink != 1 && !same_as_backup)
        {
            bail!(
                "refusing to reuse unsafe existing restore temporary {restore_name_str:?} for {label}"
            );
        }
        let urc = unsafe { libc::unlinkat(dst_dir_fd, c_restore.as_ptr(), 0) };
        if urc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::ENOENT) {
                return Err(err).with_context(|| {
                    format!(
                        "failed to unlink leftover restore temporary {restore_name_str} before restoring {label}"
                    )
                });
            }
        }
    }

    // SAFETY: both dirfds are open and names are NUL-terminated.
    let linked =
        unsafe { libc::linkat(bak_dir_fd, bak_name.as_ptr(), dst_dir_fd, c_restore.as_ptr(), 0) }
            == 0;
    if !linked {
        // Fallback bounded copy directly between pinned descriptors.
        let src_fd = unsafe {
            libc::openat(
                bak_dir_fd,
                bak_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if src_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to open backup {label} at {}",
                    bak_display.display()
                )
            });
        }
        let mut src_file = unsafe { fs::File::from_raw_fd(src_fd) };
        let src_meta = src_file.metadata().with_context(|| {
            format!(
                "failed to fstat backup {label} at {}",
                bak_display.display()
            )
        })?;
        if !src_meta.is_file() || src_meta.len() > max_bytes {
            bail!(
                "backup {label} at {} is invalid or exceeds maximum size ({max_bytes} bytes)",
                bak_display.display()
            );
        }
        let tmp_fd = unsafe {
            libc::openat(
                dst_dir_fd,
                c_restore.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if tmp_fd < 0 {
            return Err(io::Error::last_os_error()).with_context(|| {
                format!(
                    "failed to create restore temp for {label} at {}",
                    target_display.display()
                )
            });
        }
        let mut tmp_file = unsafe { fs::File::from_raw_fd(tmp_fd) };
        let copy_res: Result<()> = (|| {
            tmp_file
                .set_permissions(fs::Permissions::from_mode(0o600))
                .with_context(|| format!("failed to fchmod 0600 restore temp for {label}"))?;
            clear_and_verify_no_unsafe_acl_on_fd(
                tmp_file.as_raw_fd(),
                target_display,
                label,
                false,
            )?;
            let mut total: u64 = 0;
            let mut buf = Zeroizing::new([0u8; 65_536]);
            loop {
                let remaining = max_bytes.saturating_sub(total);
                let to_read = usize::try_from(remaining.saturating_add(1))
                    .unwrap_or(buf.len())
                    .min(buf.len());
                match src_file.read(&mut buf[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => {
                        let n_u64 = n as u64;
                        if total.saturating_add(n_u64) > max_bytes {
                            bail!("backup {label} exceeded max size during restore");
                        }
                        tmp_file.write_all(&buf[..n])?;
                        total += n_u64;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.into()),
                }
            }
            tmp_file.sync_all()?;
            Ok(())
        })();
        drop(tmp_file);
        if let Err(err) = copy_res {
            unsafe {
                libc::unlinkat(dst_dir_fd, c_restore.as_ptr(), 0);
            }
            return Err(err);
        }
    }

    // [R15-M4] Recheck destination entry identity IMMEDIATELY before `renameat`!
    if let Err(err) = verify_dst_identity() {
        unsafe {
            libc::unlinkat(dst_dir_fd, c_restore.as_ptr(), 0);
        }
        return Err(err);
    }

    // SAFETY: `dst_dir_fd` is open and both names are NUL-terminated.
    let rc = unsafe { libc::renameat(dst_dir_fd, c_restore.as_ptr(), dst_dir_fd, dst_name.as_ptr()) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        unsafe {
            libc::unlinkat(dst_dir_fd, c_restore.as_ptr(), 0);
        }
        return Err(err).with_context(|| {
            format!(
                "failed to restore {label} from {} to {}",
                bak_display.display(),
                target_display.display()
            )
        });
    }
    // Belt-and-suspenders: if `renameat` was a same-inode no-op, remove leftover restore link.
    let unlink_rc = unsafe { libc::unlinkat(dst_dir_fd, c_restore.as_ptr(), 0) };
    if unlink_rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::ENOENT) {
            return Err(err).with_context(|| {
                format!(
                    "failed to remove leftover restore temporary {restore_name_str} after restoring {label}"
                )
            });
        }
    }
    Ok(())
}

/// [R14-H3 + R15-M6] Durably removes known backup entries inside pinned `backup_dir_file`, removes
/// `backup_dir_name` via `unlinkat(AT_REMOVEDIR)` on pinned `backup_parent_file`, and syncs
/// `backup_parent_file`, propagating unexpected I/O errors so recovery records are retained until
/// plaintext key backup deletion is durable!
#[cfg(unix)]
fn remove_backup_dir_in_pinned_parent_durable(
    backup_parent_file: &fs::File,
    backup_parent_path: &Path,
    backup_dir_file: &fs::File,
    backup_dir_name: &std::ffi::CStr,
    backup_dir_display: &Path,
    backup_file_names: &[&str],
    sync_label: &str,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;

    for fname in backup_file_names {
        let c_bak = CString::new(*fname)
            .map_err(|_| anyhow!("backup filename contains NUL byte: {fname:?}"))?;
        // SAFETY: `backup_dir_file` is open and `c_bak` is NUL-terminated.
        let rc = unsafe { libc::unlinkat(backup_dir_file.as_raw_fd(), c_bak.as_ptr(), 0) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::ENOENT) {
                return Err(err).with_context(|| {
                    format!(
                        "failed to unlink backup file {fname} inside {} during durable cleanup",
                        backup_dir_display.display()
                    )
                });
            }
        }
    }
    // SAFETY: `backup_parent_file` is open and `backup_dir_name` is NUL-terminated.
    let rm_rc = unsafe {
        libc::unlinkat(
            backup_parent_file.as_raw_fd(),
            backup_dir_name.as_ptr(),
            libc::AT_REMOVEDIR,
        )
    };
    if rm_rc != 0 {
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::ENOENT) => {}
            Some(libc::ENOTEMPTY | libc::EEXIST) => {
                // Unexpected extra file inside backup dir: still durably sync the known backup
                // key unlinks before returning.
                sync_dir_file(
                    backup_dir_file,
                    backup_dir_display,
                    "backup directory after known backup file unlink",
                )?;
            }
            _ => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to remove backup directory {} during durable cleanup",
                        backup_dir_display.display()
                    )
                });
            }
        }
    }
    sync_dir_file(backup_parent_file, backup_parent_path, sync_label)?;
    Ok(())
}

/// Best-effort Drop-time wrapper around [`remove_backup_dir_in_pinned_parent_durable`].
#[cfg(unix)]
fn remove_backup_dir_in_pinned_parent(
    backup_parent_file: &fs::File,
    backup_parent_path: &Path,
    backup_dir_file: &fs::File,
    backup_dir_name: &std::ffi::CStr,
    file_count: usize,
    sync_label: &str,
) {
    let owned: Vec<String> = (0..file_count).map(|i| format!("bak-{i}.bin")).collect();
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    let _ = remove_backup_dir_in_pinned_parent_durable(
        backup_parent_file,
        backup_parent_path,
        backup_dir_file,
        backup_dir_name,
        backup_parent_path,
        &refs,
        sync_label,
    );
}

#[cfg(test)]
fn copy_regular_file_nofollow_to_private(
    src: &Path,
    dst: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (src, max_bytes, label);
        Err(unsupported_non_unix_private_write_err(
            dst,
            "create private backup copy",
        ))
    }

    #[cfg(unix)]
    {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

        let lmeta = fs::symlink_metadata(src)
            .with_context(|| format!("failed to stat {label} at {}", src.display()))?;
        if lmeta.file_type().is_symlink() {
            bail!("refusing to copy {label} symlink: {}", src.display());
        }
        if !lmeta.file_type().is_file() {
            bail!("refusing to copy non-regular {label}: {}", src.display());
        }

        let mut read_opts = fs::OpenOptions::new();
        read_opts
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        let mut src_file = read_opts
            .open(src)
            .with_context(|| format!("failed to open {label} at {}", src.display()))?;
        let src_meta = src_file
            .metadata()
            .with_context(|| format!("failed to fstat {label} at {}", src.display()))?;
        if !src_meta.is_file() {
            bail!("{label} is not a regular file: {}", src.display());
        }
        // [R13-M6] Reject oversized sources BEFORE creating or writing any bytes to `dst`.
        if src_meta.len() > max_bytes {
            bail!(
                "{label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
                src.display(),
                src_meta.len()
            );
        }

        let dst_name = dst.file_name().ok_or_else(|| {
            anyhow!(
                "refusing to copy {label} to path without regular filename: {}",
                dst.display()
            )
        })?;
        let dst_parent = match dst.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let parent_dir = open_verified_parent_dir_no_acl(dst_parent, label)?;
        let c_dst_name = CString::new(dst_name.as_bytes()).map_err(|_| {
            anyhow!(
                "backup copy filename for {label} contains NUL byte: {}",
                dst.display()
            )
        })?;
        // SAFETY: `parent_dir` is a verified ACL-free open directory fd, `c_dst_name` is
        // NUL-terminated, and variadic mode is promoted to `libc::c_uint`.
        let dst_fd = unsafe {
            libc::openat(
                parent_dir.as_raw_fd(),
                c_dst_name.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if dst_fd < 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to create private copy of {label} at {}",
                    dst.display()
                )
            });
        }
        // SAFETY: `dst_fd` was just returned by `libc::openat` and is exclusively owned here.
        let mut dst_file = unsafe { fs::File::from_raw_fd(dst_fd) };

        let copy_res: Result<()> = (|| {
            // [R11-NS-H3 + R12-NS-H2] Enforce 0o600 and clear/verify zero extended ACLs BEFORE copying bytes.
            dst_file
                .set_permissions(fs::Permissions::from_mode(0o600))
                .with_context(|| {
                    format!("failed to fchmod 0600 backup copy of {label} at {}", dst.display())
                })?;
            clear_and_verify_no_unsafe_acl_on_fd(dst_file.as_raw_fd(), dst, label, false)?;
            // [R13-M6] Stream at most `max_bytes` bytes (probing 1 extra byte to catch concurrent
            // growth) using a zeroized stack buffer; abort & unlink before `sync_all` if exceeded!
            let mut total: u64 = 0;
            let mut buf = Zeroizing::new([0u8; 65_536]);
            loop {
                let remaining = max_bytes.saturating_sub(total);
                let to_read = usize::try_from(remaining.saturating_add(1))
                    .unwrap_or(buf.len())
                    .min(buf.len());
                match src_file.read(&mut buf[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => {
                        let n_u64 = n as u64;
                        if total.saturating_add(n_u64) > max_bytes {
                            bail!(
                                "{label} at {} exceeds maximum allowed size ({max_bytes} bytes) during backup copy",
                                src.display()
                            );
                        }
                        dst_file.write_all(&buf[..n]).with_context(|| {
                            format!(
                                "failed to copy {label} from {} to {}",
                                src.display(),
                                dst.display()
                            )
                        })?;
                        total += n_u64;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to copy {label} from {} to {}",
                                src.display(),
                                dst.display()
                            )
                        });
                    }
                }
            }
            dst_file.sync_all().with_context(|| {
                format!("failed to fsync backup copy of {label} at {}", dst.display())
            })?;
            Ok(())
        })();
        drop(dst_file);
        if let Err(err) = copy_res {
            // SAFETY: `parent_dir` is valid and `c_dst_name` is NUL-terminated.
            unsafe {
                libc::unlinkat(parent_dir.as_raw_fd(), c_dst_name.as_ptr(), 0);
            }
            return Err(err);
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(not(unix), allow(dead_code))]
fn backup_existing_file(
    target: &Path,
    backup_file: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<()> {
    validate_private_write_target(target, label)?;
    if fs::hard_link(target, backup_file).is_ok() {
        let meta = fs::symlink_metadata(backup_file).with_context(|| {
            format!("failed to stat hard-linked backup of {label} at {}", backup_file.display())
        })?;
        if !meta.file_type().is_file() || meta.file_type().is_symlink() {
            let _ = fs::remove_file(backup_file);
            bail!("backup hard-link for {label} did not resolve to a regular file");
        }
        if meta.len() > max_bytes {
            let _ = fs::remove_file(backup_file);
            bail!(
                "backup {label} at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
                target.display(),
                meta.len()
            );
        }
        return Ok(());
    }
    copy_regular_file_nofollow_to_private(target, backup_file, max_bytes, label)
}

#[cfg(test)]
#[cfg_attr(not(unix), allow(dead_code))]
fn restore_from_backup(
    backup_file: &Path,
    target: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<()> {
    // [R12-NS-L1] If `target` and `backup_file` ALREADY refer to the exact same regular inode
    // (e.g., an unchanged hard-linked backup member), skip hard-link + rename completely because
    // POSIX `rename(2)` over the same inode is a no-op that would leave the temporary link behind!
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(b_meta), Ok(t_meta)) = (
            fs::symlink_metadata(backup_file),
            fs::symlink_metadata(target),
        ) && !b_meta.file_type().is_symlink()
            && b_meta.file_type().is_file()
            && !t_meta.file_type().is_symlink()
            && t_meta.file_type().is_file()
            && b_meta.dev() == t_meta.dev()
            && b_meta.ino() == t_meta.ino()
        {
            return Ok(());
        }
    }

    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let safe_prefix: String = target
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| {
            s.chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
                .take(32)
                .collect::<String>()
        })
        .filter(|s| !s.is_empty() && s != "." && s != "..")
        .unwrap_or_else(|| "noldor-restore".to_string());
    let mut nonce = [0u8; 16];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow!("OS CSPRNG failed for restore temp file suffix"))?;
    let restore_tmp = parent.join(format!(
        ".{safe_prefix}.restore-{}-{}",
        std::process::id(),
        hex::encode(nonce)
    ));

    if fs::hard_link(backup_file, &restore_tmp).is_err() {
        copy_regular_file_nofollow_to_private(backup_file, &restore_tmp, max_bytes, label)?;
    }

    if let Err(err) = fs::rename(&restore_tmp, target) {
        let _ = fs::remove_file(&restore_tmp);
        return Err(err).with_context(|| {
            format!(
                "failed to restore {label} from {} to {}",
                backup_file.display(),
                target.display()
            )
        });
    }
    // [R12-NS-L1] Belt-and-suspenders: if POSIX `rename(2)` was a same-inode no-op (e.g. due to a
    // race where `target` already became the same inode as `backup_file`), explicitly unlink
    // `restore_tmp` so an extra filename for a private key can NEVER remain on disk!
    match fs::remove_file(&restore_tmp) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to remove leftover restore temporary {} after restoring {label}",
                    restore_tmp.display()
                )
            });
        }
    }
    Ok(())
}

/// [R11-NS-M6 + R13-H5] Atomically installs a staged private file into a destination recorded as
/// initially absent with EXCLUSIVE NO-REPLACE semantics DIRECTLY THROUGH the retained verified
/// `parent_dir_file` (`dirfd`) after `fstatat` inode verification:
/// - On macOS, invokes `renameatx_np(dir_fd, tmp_name, dir_fd, dst_name, RENAME_EXCL)` (single
///   atomic syscall, zero transient `nlink == 2`), falling back to `linkat` + `unlinkat` through
///   `dir_fd` ONLY on `ENOTSUP`/`EOPNOTSUPP`.
/// - On other Unix platforms, invokes `linkat(dir_fd, tmp_name, dir_fd, dst_name, 0)` (which
///   always fails with `EEXIST` if `dst_name` already exists) followed by `unlinkat(dir_fd, tmp_name, 0)`.
#[cfg(unix)]
fn install_absent_staged_file_exclusive(
    st: &mut StagedPrivateFile,
    target: &Path,
    label: &str,
    installed_slot: &mut bool,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;

    st.verify_staged_inode(label)?;
    let dir_fd = st.parent_dir_file.as_raw_fd();

    #[cfg(target_os = "macos")]
    {
        const RENAME_EXCL: libc::c_uint = 0x0000_0004;
        unsafe extern "C" {
            fn renameatx_np(
                fromfd: libc::c_int,
                from: *const libc::c_char,
                tofd: libc::c_int,
                to: *const libc::c_char,
                flags: libc::c_uint,
            ) -> libc::c_int;
        }

        // SAFETY: `dir_fd` is an open verified directory fd and both names are NUL-terminated.
        let rc = unsafe {
            renameatx_np(
                dir_fd,
                st.tmp_name.as_ptr(),
                dir_fd,
                st.dst_name.as_ptr(),
                RENAME_EXCL,
            )
        };
        if rc == 0 {
            st.committed = true;
            *installed_slot = true;
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EEXIST) || err.kind() == io::ErrorKind::AlreadyExists {
            bail!(
                "refusing to overwrite destination {} for {label}: destination already exists \
                 (possible Unicode/case normalization collision or concurrent creation)",
                target.display()
            );
        }
        if !matches!(
            err.raw_os_error(),
            Some(libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Err(err).with_context(|| {
                format!(
                    "failed to exclusively install {label} from {} to {}",
                    st.tmp_path.display(),
                    target.display()
                )
            });
        }
    }

    // SAFETY: `dir_fd` is an open verified directory fd and both names are NUL-terminated.
    let link_rc = unsafe {
        libc::linkat(
            dir_fd,
            st.tmp_name.as_ptr(),
            dir_fd,
            st.dst_name.as_ptr(),
            0,
        )
    };
    if link_rc == 0 {
        // Destination now exists on disk — mark installed immediately so any subsequent error
        // (including unlinking the staged temp file) rolls back `target` cleanly.
        *installed_slot = true;
        // SAFETY: `dir_fd` is valid and `st.tmp_name` is NUL-terminated.
        let unlink_rc = unsafe { libc::unlinkat(dir_fd, st.tmp_name.as_ptr(), 0) };
        if unlink_rc != 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to unlink staged temporary {label} {} after exclusive link to {}",
                    st.tmp_path.display(),
                    target.display()
                )
            });
        }
        st.committed = true;
        Ok(())
    } else {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EEXIST) || err.kind() == io::ErrorKind::AlreadyExists {
            bail!(
                "refusing to overwrite destination {} for {label}: destination already exists \
                 (possible Unicode/case normalization collision or concurrent creation)",
                target.display()
            );
        }
        Err(err).with_context(|| {
            format!(
                "failed to exclusively link {label} from {} to {}",
                st.tmp_path.display(),
                target.display()
            )
        })
    }
}

#[cfg(unix)]
fn max_backup_bytes_for_tx_target(
    idx: usize,
    label: &str,
    tx_ctx: Option<&StandaloneTxContext<'_>>,
) -> u64 {
    if let Some(ctx) = tx_ctx {
        if idx == ctx.key_idx {
            return MAX_AUDIT_KEY_FILE_BYTES as u64;
        }
        if idx == ctx.enc_idx {
            return MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES as u64;
        }
        if ctx.summary_idx == Some(idx) {
            return MAX_GEN_SUMMARY_FILE_BYTES as u64;
        }
    }
    match label {
        "audit archive key" => MAX_AUDIT_KEY_FILE_BYTES as u64,
        "summary receipt" => MAX_GEN_SUMMARY_FILE_BYTES as u64,
        _ => MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES as u64,
    }
}

/// [R6-N-H4] Crash-safe generation-backed atomic persistence across multiple private files (test
/// wrapper calling [`commit_generation_files_atomic_with_tx`] without a standalone tx marker).
#[cfg(test)]
fn commit_generation_files_atomic(
    out_dir: &Path,
    files: &[(&Path, &[u8], &str)],
    fault: GenerationFault,
) -> Result<()> {
    commit_generation_files_atomic_with_tx(out_dir, files, None, fault)
}

#[cfg_attr(not(unix), allow(dead_code))]
fn commit_generation_files_atomic_with_tx(
    out_dir: &Path,
    files: &[(&Path, &[u8], &str)],
    tx_ctx: Option<StandaloneTxContext<'_>>,
    fault: GenerationFault,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = fault;
        let _ = (files, tx_ctx);
        Err(unsupported_non_unix_private_write_err(
            out_dir,
            "atomically commit private generation files",
        ))
    }

    #[cfg(unix)]
    {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::ffi::OsStrExt as _;

    // 1. Reject any pairwise target alias (lexical, symlinked parent, hard-link, or case-insensitive).
    for i in 0..files.len() {
        for j in (i + 1)..files.len() {
            if paths_refer_to_same_target(files[i].0, files[j].0)? {
                bail!(
                    "{} path and {} path must be distinct: {} vs {}",
                    files[i].2,
                    files[j].2,
                    files[i].0.display(),
                    files[j].0.display()
                );
            }
        }
    }

    // 2. Pre-validate every target path and extract NUL-free basenames before mutating disk.
    let mut dst_names: Vec<CString> = Vec::with_capacity(files.len());
    for &(path, _, label) in files {
        validate_private_write_target(path, label)?;
        let fname = path.file_name().ok_or_else(|| {
            anyhow!(
                "refusing to write {label} to path without a regular file name: {}",
                path.display()
            )
        })?;
        let c_name = CString::new(fname.as_bytes()).map_err(|_| {
            anyhow!(
                "destination {label} file name contains NUL byte: {}",
                path.display()
            )
        })?;
        dst_names.push(c_name);
    }

    // 3. [R10-NS-M9] Ensure `backup_parent` (`tx_path.parent()` when transactional, else `out_dir`)
    //    AND every distinct target parent directory exists durably before pinning descriptors.
    let out_dir_parent = if out_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        out_dir
    };
    let backup_parent = tx_ctx
        .as_ref()
        .and_then(|ctx| ctx.tx_path.parent())
        .filter(|p| !p.as_os_str().is_empty() && !dirs_match_platform(out_dir_parent, p))
        .unwrap_or(out_dir_parent);
    create_dir_all_private_durable(backup_parent).with_context(|| {
        format!(
            "failed to durably create output directory {}",
            backup_parent.display()
        )
    })?;
    let mut created_parents: Vec<PathBuf> = vec![backup_parent.to_path_buf()];
    for &(path, _, label) in files {
        let target_parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if !created_parents
            .iter()
            .any(|seen| dirs_match_platform(seen, target_parent))
        {
            create_dir_all_private_durable(target_parent).with_context(|| {
                format!(
                    "failed to durably create parent directory {} for {label}",
                    target_parent.display()
                )
            })?;
            created_parents.push(target_parent.to_path_buf());
        }
    }

    // 4. [R10-NS-L1 + R14-H3 + R15-M5] Walk trusted ancestors and pin EVERY parent directory
    //    (each target, `backup_parent`, `tx_parent`, and optional `superseded_gen_dir` parent) ONCE
    //    via `open_verified_parent_dir_no_acl`, retaining each target's OWN verified descriptor
    //    (NEVER collapsing descriptors solely by `(dev, ino)` so Linux read-only bind mounts
    //    sharing `(dev, ino)` with a writable view cannot be bypassed!). Reuse these EXACT SAME
    //    pinned descriptors across destination checks, backup creation, `.tx.json` publication,
    //    staging, installation, rollback, and final `sync_all()` — NEVER reopening pathnames!
    struct PinnedDir {
        path: PathBuf,
        file: fs::File,
    }
    let mut pinned_dirs: Vec<PinnedDir> = Vec::new();
    let mut pin_dir = |dir_path: &Path, label: &str| -> Result<usize> {
        fault.before_open(dir_path)?;
        let dir_file = open_verified_parent_dir_no_acl(dir_path, label)?;
        let idx = pinned_dirs.len();
        pinned_dirs.push(PinnedDir {
            path: dir_path.to_path_buf(),
            file: dir_file,
        });
        Ok(idx)
    };

    let mut target_dir_idxs: Vec<usize> = Vec::with_capacity(files.len());
    for &(path, _, label) in files {
        let target_parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        target_dir_idxs.push(pin_dir(target_parent, label)?);
    }
    let backup_parent_dir_idx = pin_dir(backup_parent, "backup generation directory")?;
    let tx_pin_info: Option<(usize, CString, PathBuf)> = if let Some(ref ctx) = tx_ctx {
        let tx_parent = ctx
            .tx_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(backup_parent);
        let tx_name_os = ctx.tx_path.file_name().ok_or_else(|| {
            anyhow!(
                "standalone audit transaction marker path {} has no file name",
                ctx.tx_path.display()
            )
        })?;
        let c_tx_name = CString::new(tx_name_os.as_bytes()).map_err(|_| {
            anyhow!(
                "standalone audit transaction marker file name contains NUL byte: {}",
                ctx.tx_path.display()
            )
        })?;
        let tx_dir_idx = pin_dir(tx_parent, "standalone audit transaction marker")?;
        Some((tx_dir_idx, c_tx_name, tx_parent.to_path_buf()))
    } else {
        None
    };
    let superseded_gen_pin: Option<(usize, PathBuf, String)> =
        if let Some((mdir, old_name)) = tx_ctx.as_ref().and_then(|c| c.superseded_gen_dir) {
            let mdir_idx = pin_dir(mdir, "superseded generation directory parent")?;
            Some((mdir_idx, mdir.to_path_buf(), old_name.to_string()))
        } else {
            None
        };

    // 5. [R14-H3 + R15-M6] Inspect destination existence AND compute `prev_sha256s` strictly
    //    read-only through each target's pinned `parent_dir_file` BEFORE creating ANY backup or
    //    staging file on disk so `.tx.json` (`Preparing`) can be durably synced BEFORE any old
    //    plaintext key backup copy is created!
    let mut existed = Vec::with_capacity(files.len());
    let mut prev_sha256s: Vec<Option<[u8; 32]>> = vec![None; files.len()];
    for (idx, &(path, _, label)) in files.iter().enumerate() {
        let max_bytes = max_backup_bytes_for_tx_target(idx, label, tx_ctx.as_ref());
        let max_bytes_usize = usize::try_from(max_bytes).unwrap_or(usize::MAX);
        match sha256_regular_file_at_dirfd(
            &pinned_dirs[target_dir_idxs[idx]].file,
            &dst_names[idx],
            path,
            max_bytes_usize,
            label,
        )? {
            Some((digest, _, _)) => {
                existed.push(true);
                prev_sha256s[idx] = Some(digest);
            }
            None => {
                existed.push(false);
            }
        }
    }

    // 6. [R14-M3 + R15-M6] Pre-choose ALL transaction-owned temporary/backup/restore filenames
    //    UPFRONT before creating ANY key material on disk:
    //    - `planned_backup_dir_name` + `bak-{idx}.bin` (when `any_had_prev`)
    //    - `planned_tmp_names[idx]` (staging filenames)
    //    - `planned_restore_names[idx]` (journaled rollback/recovery restore filenames!)
    let any_had_prev = existed.iter().any(|&e| e);
    let planned_backup_dir_name: Option<String> = if any_had_prev {
        Some(generate_backup_dir_name()?)
    } else {
        None
    };
    let mut planned_backup_file_names: Vec<Option<String>> = vec![None; files.len()];
    let mut planned_tmp_names: Vec<String> = Vec::with_capacity(files.len());
    let mut planned_restore_names: Vec<Option<String>> = vec![None; files.len()];
    for (idx, &(path, _, label)) in files.iter().enumerate() {
        let fname = path.file_name().ok_or_else(|| {
            anyhow!(
                "refusing to stage {label} for path without a file name: {}",
                path.display()
            )
        })?;
        planned_tmp_names.push(generate_staged_tmp_name(fname, label)?);
        if existed[idx] {
            planned_backup_file_names[idx] = Some(format!("bak-{idx}.bin"));
            planned_restore_names[idx] = Some(generate_restore_tmp_name(fname, label)?);
        }
    }

    let build_tx_marker = |phase: StandaloneTxPhase| -> Result<Option<StandaloneAuditTxMarker>> {
        let Some(ref ctx) = tx_ctx else {
            return Ok(None);
        };
        let (enc_target, enc_data, _) = files[ctx.enc_idx];
        let (key_target, key_data, _) = files[ctx.key_idx];
        let canon_path = |target: &Path| -> Result<PathBuf> {
            let (p, n) = split_canonical_parent_and_name(target)?;
            Ok(match n {
                Some(name) => p.join(name),
                None => p,
            })
        };
        let canon_enc = canon_path(enc_target)?;
        let canon_key = canon_path(key_target)?;
        let prev_enc_sha256 = prev_sha256s[ctx.enc_idx].map(hex::encode);
        let prev_key_sha256 = prev_sha256s[ctx.key_idx].map(hex::encode);
        let (
            summary_path_display,
            summary_path_hex,
            summary_sha256,
            had_prev_summary,
            backup_summary_file,
            prev_summary_sha256,
        ) = if let Some(sidx) = ctx.summary_idx {
            let (sum_target, sum_data, _) = files[sidx];
            let canon_sum = canon_path(sum_target)?;
            let prev_sum = prev_sha256s[sidx].map(hex::encode);
            let bname = planned_backup_file_names[sidx].clone();
            (
                Some(canon_sum.to_string_lossy().into_owned()),
                Some(encode_path_bytes_hex(&canon_sum)),
                Some(sha256_bytes_hex(sum_data)),
                Some(existed[sidx]),
                bname,
                prev_sum,
            )
        } else {
            (None, None, None, None, None, None)
        };
        Ok(Some(StandaloneAuditTxMarker {
            version: STANDALONE_AUDIT_TX_VERSION,
            phase,
            enc_path: canon_enc.to_string_lossy().into_owned(),
            key_path: canon_key.to_string_lossy().into_owned(),
            enc_path_hex: Some(encode_path_bytes_hex(&canon_enc)),
            key_path_hex: Some(encode_path_bytes_hex(&canon_key)),
            enc_sha256: sha256_bytes_hex(enc_data),
            key_sha256: sha256_bytes_hex(key_data),
            had_prev_enc: existed[ctx.enc_idx],
            had_prev_key: existed[ctx.key_idx],
            summary_path: summary_path_display,
            summary_path_hex,
            summary_sha256,
            had_prev_summary,
            backup_summary_file,
            prev_summary_sha256,
            backup_dir_name: planned_backup_dir_name.clone(),
            backup_enc_file: planned_backup_file_names[ctx.enc_idx].clone(),
            backup_key_file: planned_backup_file_names[ctx.key_idx].clone(),
            prev_enc_sha256,
            prev_key_sha256,
            staged_enc_file: Some(planned_tmp_names[ctx.enc_idx].clone()),
            staged_key_file: Some(planned_tmp_names[ctx.key_idx].clone()),
            staged_summary_file: ctx
                .summary_idx
                .map(|sidx| planned_tmp_names[sidx].clone()),
            restore_enc_file: planned_restore_names[ctx.enc_idx].clone(),
            restore_key_file: planned_restore_names[ctx.key_idx].clone(),
            restore_summary_file: ctx
                .summary_idx
                .and_then(|sidx| planned_restore_names[sidx].clone()),
            pending_gen_dir: None,
            superseded_gen_dir: superseded_gen_pin
                .as_ref()
                .map(|(_, _, old_name)| old_name.clone()),
        }))
    };

    let check_tx_inode_not_aliased_by_targets =
        |tx_dir_idx: usize, c_tx_name: &CString, tx_path: &Path| -> Option<anyhow::Error> {
            let mut tx_st: libc::stat = unsafe { std::mem::zeroed() };
            let tx_stat_rc = unsafe {
                libc::fstatat(
                    pinned_dirs[tx_dir_idx].file.as_raw_fd(),
                    c_tx_name.as_ptr(),
                    &mut tx_st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if tx_stat_rc != 0 {
                return Some(anyhow!(io::Error::last_os_error()).context(format!(
                    "failed to fstatat standalone audit transaction marker {}",
                    tx_path.display()
                )));
            }
            let tx_inode = (tx_st.st_dev as u64, tx_st.st_ino as u64);
            for (idx, &(target_path, _, target_label)) in files.iter().enumerate() {
                let mut t_st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe {
                    libc::fstatat(
                        pinned_dirs[target_dir_idxs[idx]].file.as_raw_fd(),
                        dst_names[idx].as_ptr(),
                        &mut t_st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                    && (t_st.st_dev as u64, t_st.st_ino as u64) == tx_inode
                {
                    return Some(anyhow!(
                        "{target_label} path {} aliases internal standalone audit transaction marker {} (same filesystem inode {:?})",
                        target_path.display(),
                        tx_path.display(),
                        tx_inode
                    ));
                }
            }
            None
        };

    // 6a. [R15-M6] When creating old-key backups (`any_had_prev`), durably publish `.tx.json` in
    //     `phase = Preparing` recording `planned_backup_dir_name` and `bak-*.bin` BEFORE creating
    //     ANY backup copy on disk! If a crash (`SIGKILL`) occurs while writing backups, recovery
    //     finds `Preparing` and durably deletes the partial backup directory before retiring `.tx.json`.
    let mut tx_marker_written = false;
    let mut tx_alias_checked = false;
    if any_had_prev
        && let (Some(ctx), Some((tx_dir_idx, c_tx_name, tx_parent_path))) =
            (tx_ctx.as_ref(), tx_pin_info.as_ref())
    {
        let prep_marker = build_tx_marker(StandaloneTxPhase::Preparing)?
            .expect("tx_ctx is Some when building Preparing marker");
        match write_standalone_tx_marker_in_pinned_dir(
            &pinned_dirs[*tx_dir_idx].file,
            tx_parent_path,
            c_tx_name,
            ctx.tx_path,
            &prep_marker,
            false,
        )? {
            StagedCommitOutcome::Committed => {
                tx_marker_written = true;
            }
            StagedCommitOutcome::PreRenameErr(err)
            | StagedCommitOutcome::PostRenameSyncErr(err) => {
                return Err(err);
            }
        }
        if let Some(err) = check_tx_inode_not_aliased_by_targets(*tx_dir_idx, c_tx_name, ctx.tx_path)
        {
            if superseded_gen_pin.is_none() {
                let _ = unlink_verified_tx_marker_in_pinned_dir(
                    &pinned_dirs[*tx_dir_idx].file,
                    tx_parent_path,
                    c_tx_name,
                    ctx.tx_path,
                    None,
                );
            }
            return Err(err);
        }
        tx_alias_checked = true;
    }

    // 6b. [R12-NS-L2 + R14-H3 + R15-M6] Snapshot any pre-existing targets into the pre-journaled
    //     private 0o700 backup generation directory inside pinned `backup_parent`, verifying every
    //     backup digest matches `prev_sha256s[idx]`!
    struct PinnedBackupDir {
        c_name: CString,
        path: PathBuf,
        file: fs::File,
    }
    struct BackupDirCleanupGuard {
        armed: bool,
        backup_parent_file: fs::File,
        backup_parent_path: PathBuf,
        backup_dir_file: fs::File,
        backup_dir_c_name: CString,
        file_count: usize,
    }
    impl BackupDirCleanupGuard {
        fn new(
            backup_parent_file: &fs::File,
            backup_parent_path: &Path,
            backup_dir_file: &fs::File,
            backup_dir_c_name: CString,
            file_count: usize,
        ) -> Result<Self> {
            Ok(Self {
                armed: true,
                backup_parent_file: backup_parent_file.try_clone()?,
                backup_parent_path: backup_parent_path.to_path_buf(),
                backup_dir_file: backup_dir_file.try_clone()?,
                backup_dir_c_name,
                file_count,
            })
        }
        fn disarm(&mut self) {
            self.armed = false;
        }
    }
    impl Drop for BackupDirCleanupGuard {
        fn drop(&mut self) {
            if self.armed {
                remove_backup_dir_in_pinned_parent(
                    &self.backup_parent_file,
                    &self.backup_parent_path,
                    &self.backup_dir_file,
                    &self.backup_dir_c_name,
                    self.file_count,
                    "output directory (pre-tx backup cleanup)",
                );
            }
        }
    }

    let mut backup_dir_opt: Option<PinnedBackupDir> = None;
    let mut backup_guard: Option<BackupDirCleanupGuard> = None;
    let mut backup_file_names: Vec<Option<(String, CString, PathBuf)>> = vec![None; files.len()];
    if let Some(ref bdir_name) = planned_backup_dir_name {
        let (bdir_file, bdir_path) = create_named_private_backup_dir_in_pinned_parent(
            &pinned_dirs[backup_parent_dir_idx].file,
            &pinned_dirs[backup_parent_dir_idx].path,
            bdir_name,
        )?;
        let c_bdir_name = CString::new(bdir_name.as_str())
            .map_err(|_| anyhow!("backup directory name contains NUL byte"))?;
        backup_guard = Some(BackupDirCleanupGuard::new(
            &pinned_dirs[backup_parent_dir_idx].file,
            &pinned_dirs[backup_parent_dir_idx].path,
            &bdir_file,
            c_bdir_name.clone(),
            files.len(),
        )?);
        let backup_populate_res: Result<()> = (|| {
            for (idx, &(path, _, label)) in files.iter().enumerate() {
                if !existed[idx] {
                    continue;
                }
                let bak_name_str = planned_backup_file_names[idx]
                    .clone()
                    .expect("planned_backup_file_names present when existed[idx]");
                let c_bak_name = CString::new(bak_name_str.as_str())
                    .map_err(|_| anyhow!("backup file name contains NUL byte"))?;
                let bak_display = bdir_path.join(&bak_name_str);
                let max_bytes = max_backup_bytes_for_tx_target(idx, label, tx_ctx.as_ref());
                let prev_digest = backup_existing_file_in_pinned_dirs(
                    &pinned_dirs[target_dir_idxs[idx]].file,
                    &dst_names[idx],
                    path,
                    &bdir_file,
                    &c_bak_name,
                    &bak_display,
                    max_bytes,
                    label,
                )?;
                if let Some(expected_prev) = prev_sha256s[idx]
                    && !bool::from(prev_digest.ct_eq(&expected_prev))
                {
                    bail!(
                        "existing {label} at {} changed concurrently while creating backup copy",
                        path.display()
                    );
                }
                backup_file_names[idx] = Some((bak_name_str, c_bak_name, bak_display));
            }
            sync_dir_file(&bdir_file, &bdir_path, "backup generation directory")?;
            sync_dir_file(
                &pinned_dirs[backup_parent_dir_idx].file,
                &pinned_dirs[backup_parent_dir_idx].path,
                "output directory (pre-commit)",
            )?;
            Ok(())
        })();
        if let Err(err) = backup_populate_res {
            // Durably clean up partial backup dir BEFORE retiring `Preparing` `.tx.json`!
            if let Some(ref mut g) = backup_guard {
                g.disarm();
            }
            let bak_refs: Vec<&str> = planned_backup_file_names
                .iter()
                .filter_map(|o| o.as_deref())
                .collect();
            let cleaned = remove_backup_dir_in_pinned_parent_durable(
                &pinned_dirs[backup_parent_dir_idx].file,
                &pinned_dirs[backup_parent_dir_idx].path,
                &bdir_file,
                &c_bdir_name,
                &bdir_path,
                &bak_refs,
                "output directory (failed backup cleanup)",
            )
            .is_ok();
            if cleaned
                && tx_marker_written
                && superseded_gen_pin.is_none()
                && let (Some(ctx), Some((tx_dir_idx, c_tx_name, tx_parent_path))) =
                    (tx_ctx.as_ref(), tx_pin_info.as_ref())
            {
                let _ = unlink_verified_tx_marker_in_pinned_dir(
                    &pinned_dirs[*tx_dir_idx].file,
                    tx_parent_path,
                    c_tx_name,
                    ctx.tx_path,
                    None,
                );
            }
            return Err(err);
        }
        backup_dir_opt = Some(PinnedBackupDir {
            c_name: c_bdir_name,
            path: bdir_path,
            file: bdir_file,
        });

        fault.after_backup(|| {
            if let Some(g) = &mut backup_guard {
                g.disarm();
            }
        })?;
    }

    // 7. [R14-M3 + R15-M6] Publish & durably sync `.{enc_name}.tx.json` in `phase = InFlight`
    //    (recording all pre-chosen backup, staged, and restore filenames + digests) BEFORE creating
    //    or writing ANY staged file (especially plaintext `audit.key`) on disk!
    if let (Some(ctx), Some((tx_dir_idx, c_tx_name, tx_parent_path))) =
        (tx_ctx.as_ref(), tx_pin_info.as_ref())
    {
        let marker = build_tx_marker(StandaloneTxPhase::InFlight)?
            .expect("tx_ctx is Some when building InFlight marker");
        match write_standalone_tx_marker_in_pinned_dir(
            &pinned_dirs[*tx_dir_idx].file,
            tx_parent_path,
            c_tx_name,
            ctx.tx_path,
            &marker,
            fault.fail_marker_sync(),
        )? {
            StagedCommitOutcome::Committed => {
                if let Some(ref mut g) = backup_guard {
                    g.disarm();
                }
                tx_marker_written = true;
            }
            StagedCommitOutcome::PreRenameErr(err) => {
                // Rename never took effect -> keep `backup_guard` armed if non-transactional, or
                // durably remove backups BEFORE retiring `Preparing` marker!
                if tx_marker_written {
                    if let Some(ref mut g) = backup_guard {
                        g.disarm();
                    }
                    let bak_refs: Vec<&str> = planned_backup_file_names
                        .iter()
                        .filter_map(|o| o.as_deref())
                        .collect();
                    let cleaned = match backup_dir_opt.as_ref() {
                        Some(bdir) => remove_backup_dir_in_pinned_parent_durable(
                            &pinned_dirs[backup_parent_dir_idx].file,
                            &pinned_dirs[backup_parent_dir_idx].path,
                            &bdir.file,
                            &bdir.c_name,
                            &bdir.path,
                            &bak_refs,
                            "output directory (pre-inflight backup cleanup)",
                        )
                        .is_ok(),
                        None => true,
                    };
                    if cleaned && superseded_gen_pin.is_none() {
                        let _ = unlink_verified_tx_marker_in_pinned_dir(
                            &pinned_dirs[*tx_dir_idx].file,
                            tx_parent_path,
                            c_tx_name,
                            ctx.tx_path,
                            None,
                        );
                    }
                }
                return Err(err);
            }
            StagedCommitOutcome::PostRenameSyncErr(err) => {
                // [R12-NS-M4] Marker rename ALREADY succeeded and `.tx.json` is visible on disk!
                // Disarm `backup_guard` so the backup directory is RETAINED for crash recovery.
                if let Some(ref mut g) = backup_guard {
                    g.disarm();
                }
                return Err(err).with_context(|| {
                    format!(
                        "standalone audit transaction marker rename succeeded at {} \
                         but post-rename parent directory fsync failed; retaining backup directory for crash recovery",
                        ctx.tx_path.display()
                    )
                });
            }
        }

        if !tx_alias_checked
            && let Some(err) =
                check_tx_inode_not_aliased_by_targets(*tx_dir_idx, c_tx_name, ctx.tx_path)
        {
            let bak_refs: Vec<&str> = planned_backup_file_names
                .iter()
                .filter_map(|o| o.as_deref())
                .collect();
            let cleaned = match backup_dir_opt.as_ref() {
                Some(bdir) => remove_backup_dir_in_pinned_parent_durable(
                    &pinned_dirs[backup_parent_dir_idx].file,
                    &pinned_dirs[backup_parent_dir_idx].path,
                    &bdir.file,
                    &bdir.c_name,
                    &bdir.path,
                    &bak_refs,
                    "output directory (tx alias cleanup)",
                )
                .is_ok(),
                None => true,
            };
            if cleaned && superseded_gen_pin.is_none() {
                let _ = unlink_verified_tx_marker_in_pinned_dir(
                    &pinned_dirs[*tx_dir_idx].file,
                    tx_parent_path,
                    c_tx_name,
                    ctx.tx_path,
                    None,
                );
            }
            return Err(err);
        }
    } else if let Some(ref mut g) = backup_guard {
        // Non-transactional commit now takes ownership of the backup directory across step 8/9.
        g.disarm();
    }

    // 8. [R14-H3 + R14-M3] Stage all files using their pre-chosen marker-recorded names directly
    //    inside each target's own pinned parent descriptor, install all staged files into place,
    //    and fsync ALL pinned parent directories via the EXACT SAME descriptors!
    let mut staged: Vec<Option<StagedPrivateFile>> = (0..files.len()).map(|_| None).collect();
    let mut renamed = vec![false; files.len()];
    let commit_res: Result<()> = (|| {
        for (idx, &(_target, data, label)) in files.iter().enumerate() {
            let dir_idx = target_dir_idxs[idx];
            let st_file = stage_private_temp_file_in_pinned_dir(
                &pinned_dirs[dir_idx].file,
                &pinned_dirs[dir_idx].path,
                dst_names[idx].clone(),
                planned_tmp_names[idx].clone(),
                data,
                label,
            )?;
            staged[idx] = Some(st_file);

            fault.after_stage(idx, label)?;
        }

        for (idx, &(target, _, label)) in files.iter().enumerate() {
            fault.before_rename(idx, files)?;
            let mut st = staged[idx]
                .take()
                .ok_or_else(|| anyhow!("missing staged file for {label}"))?;
            if existed[idx] {
                st.rename_into_place_in_retained_dir(target, label)?;
                renamed[idx] = true;
            } else {
                install_absent_staged_file_exclusive(&mut st, target, label, &mut renamed[idx])?;
            }

            fault.after_rename(idx, label)?;
        }

        fault.before_sync()?;
        for pinned in &pinned_dirs {
            sync_dir_file(&pinned.file, &pinned.path, "generation target directory")?;
        }
        Ok(())
    })();

    if fault.interrupted(&mut staged, commit_res.is_ok())? {
        return commit_res;
    }

    let cleanup_backups_and_superseded_durable = |sync_label: &str, rollback: bool| -> Result<()> {
        if let Some(ref bdir) = backup_dir_opt {
            fault.before_backup_cleanup(&bdir.path, rollback)?;
            let bak_refs: Vec<&str> = planned_backup_file_names
                .iter()
                .filter_map(|o| o.as_deref())
                .collect();
            remove_backup_dir_in_pinned_parent_durable(
                &pinned_dirs[backup_parent_dir_idx].file,
                &pinned_dirs[backup_parent_dir_idx].path,
                &bdir.file,
                &bdir.c_name,
                &bdir.path,
                &bak_refs,
                sync_label,
            )?;
        }
        if let Some((mdir_idx, ref mdir_path, ref old_gen_name)) = superseded_gen_pin {
            remove_known_gen_dir_in_pinned_parent_durable(
                &pinned_dirs[mdir_idx].file,
                mdir_path,
                old_gen_name,
                "output directory (post-generation-cleanup)",
            )?;
        }
        Ok(())
    };

    // 9. On ANY staging, rename, or fsync error, roll back all installed targets strictly through
    //    the pinned descriptors using pre-journaled restore filenames, unlink uncommitted staged
    //    files, and fsync all pinned dirs!
    if let Err(commit_err) = commit_res {
        let mut rollback_errors: Vec<String> = Vec::new();
        for (idx, &(target, _, label)) in files.iter().enumerate() {
            if !renamed[idx] {
                continue;
            }
            if let (Some(bdir), Some((_, c_bak_name, bak_display)), Some(restore_name)) = (
                backup_dir_opt.as_ref(),
                backup_file_names[idx].as_ref(),
                planned_restore_names[idx].as_deref(),
            ) {
                let max_bytes = max_backup_bytes_for_tx_target(idx, label, tx_ctx.as_ref());
                if let Err(re) = restore_from_backup_in_pinned_dirs(
                    &bdir.file,
                    c_bak_name,
                    bak_display,
                    &pinned_dirs[target_dir_idxs[idx]].file,
                    &dst_names[idx],
                    target,
                    restore_name,
                    None,
                    max_bytes,
                    label,
                ) {
                    rollback_errors.push(format!("{label} ({}): {re:#}", target.display()));
                }
            } else {
                // SAFETY: pinned target dirfd is open and `dst_names[idx]` is NUL-terminated.
                let rc = unsafe {
                    libc::unlinkat(
                        pinned_dirs[target_dir_idxs[idx]].file.as_raw_fd(),
                        dst_names[idx].as_ptr(),
                        0,
                    )
                };
                if rc != 0 {
                    let re = io::Error::last_os_error();
                    if re.raw_os_error() != Some(libc::ENOENT) {
                        rollback_errors.push(format!(
                            "remove newly created {label} ({}): {re}",
                            target.display()
                        ));
                    }
                }
            }
        }
        // Drop remaining uncommitted staged temp files (unlinking via their pinned parent dirfds)
        // BEFORE syncing `&pinned_dirs` so those unlinks are also durably flushed!
        drop(staged);

        fault.rollback_sync(backup_parent, &mut rollback_errors);
        for pinned in &pinned_dirs {
            if let Err(re) =
                sync_dir_file(&pinned.file, &pinned.path, "generation rollback directory")
            {
                rollback_errors.push(format!(
                    "fsync rollback directory {}: {re:#}",
                    pinned.path.display()
                ));
            }
        }

        if !rollback_errors.is_empty() {
            if let Some(ref bdir) = backup_dir_opt {
                return Err(commit_err).with_context(|| {
                    format!(
                        "atomic generation commit failed and rollback reported errors ({}); \
                         intact previous generation preserved in {}",
                        rollback_errors.join("; "),
                        bdir.path.display()
                    )
                });
            }
            return Err(commit_err).with_context(|| {
                format!(
                    "atomic generation commit failed and rollback reported errors ({})",
                    rollback_errors.join("; ")
                )
            });
        }

        // [R15-M6] Rollback durably restored previous state -> FIRST transition `.tx.json` to
        // `CleanupOnly` (if backups/superseded gens exist), THEN durably delete backup copies &
        // `fsync(backup_parent)` BEFORE unlinking `.tx.json` so plaintext key copies NEVER outlive
        // their recovery record!
        if tx_marker_written
            && let (Some(ctx), Some((tx_dir_idx, c_tx_name, tx_parent_path))) =
                (tx_ctx.as_ref(), tx_pin_info.as_ref())
        {
            if backup_dir_opt.is_some() || superseded_gen_pin.is_some() {
                let cleanup_marker = build_tx_marker(StandaloneTxPhase::CleanupOnly)?
                    .expect("tx_ctx is Some when building CleanupOnly marker");
                match write_standalone_tx_marker_in_pinned_dir(
                    &pinned_dirs[*tx_dir_idx].file,
                    tx_parent_path,
                    c_tx_name,
                    ctx.tx_path,
                    &cleanup_marker,
                    false,
                )? {
                    StagedCommitOutcome::Committed => {}
                    StagedCommitOutcome::PreRenameErr(err)
                    | StagedCommitOutcome::PostRenameSyncErr(err) => {
                        return Err(commit_err).with_context(|| {
                            format!(
                                "atomic generation rollback restored files, but transitioning transaction marker to cleanup_only failed ({err:#}); preserving backup directory"
                            )
                        });
                    }
                }
            }

            if let Err(cleanup_err) = cleanup_backups_and_superseded_durable(
                "output directory (post-rollback)",
                true,
            ) {
                return Err(commit_err).with_context(|| {
                    format!(
                        "atomic generation rollback restored files, but backup cleanup failed ({cleanup_err:#}); retaining cleanup_only transaction marker for retry"
                    )
                });
            }

            let unlink_res = fault.before_rollback_unlink(ctx.tx_path).and_then(|()| {
                let rc = unsafe {
                    libc::unlinkat(
                        pinned_dirs[*tx_dir_idx].file.as_raw_fd(),
                        c_tx_name.as_ptr(),
                        0,
                    )
                };
                if rc == 0 {
                    Ok(())
                } else {
                    let e = io::Error::last_os_error();
                    if e.raw_os_error() == Some(libc::ENOENT) {
                        Ok(())
                    } else {
                        Err(e).with_context(|| {
                            format!(
                                "failed to remove standalone audit transaction marker {} after rollback",
                                ctx.tx_path.display()
                            )
                        })
                    }
                }
            });
            if let Err(marker_err) = unlink_res {
                return Err(commit_err).with_context(|| {
                    format!(
                        "atomic generation rollback restored files and removed backups, but transaction marker cleanup failed ({marker_err:#})"
                    )
                });
            }
            let sync_res = fault.before_rollback_sync(tx_parent_path).and_then(|()| {
                sync_dir_file(
                    &pinned_dirs[*tx_dir_idx].file,
                    tx_parent_path,
                    "standalone audit transaction marker parent",
                )
            });
            if let Err(sync_err) = sync_res {
                return Err(commit_err).with_context(|| {
                    format!(
                        "atomic generation rollback restored files and removed backups, but post-unlink marker parent fsync failed ({sync_err:#})"
                    )
                });
            }
        } else {
            let _ = cleanup_backups_and_superseded_durable(
                "output directory (post-rollback)",
                true,
            );
        }
        return Err(commit_err);
    }

    // 10. [R15-M6] ONLY AFTER all renames AND pinned directory fsyncs succeed:
    //     FIRST durably delete backup copies/dir + `fsync(backup_parent)` AND any superseded
    //     generation directory + `fsync(manifest_dir)` (retaining `.tx.json` if cleanup fails!);
    //     ONLY THEN unlink `.tx.json` through its pinned parent descriptor AND durably fsync it!
    cleanup_backups_and_superseded_durable(
        "output directory (post-cleanup)",
        false,
    )?;

    if tx_marker_written
        && let (Some(ctx), Some((tx_dir_idx, c_tx_name, tx_parent_path))) =
            (tx_ctx.as_ref(), tx_pin_info.as_ref())
    {
        let rc = unsafe {
            libc::unlinkat(
                pinned_dirs[*tx_dir_idx].file.as_raw_fd(),
                c_tx_name.as_ptr(),
                0,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "failed to remove completed standalone audit transaction marker {}",
                    ctx.tx_path.display()
                )
            });
        }
        fault.before_commit_marker_sync(tx_parent_path)?;
        sync_dir_file(
            &pinned_dirs[*tx_dir_idx].file,
            tx_parent_path,
            "standalone audit transaction marker parent",
        )?;
    }

    Ok(())
    }
}

/// Atomically writes `data` to `path` with restrictive `0o600` permissions on Unix.
///
/// Refuses symlinks and non-regular files at `path`, stages into a CSPRNG-suffixed temporary file
/// in the same directory created with `O_CREAT | O_EXCL | O_NOFOLLOW`, enforces `0o600` via
/// fd-based `fchmod` before `sync_all`, and atomically renames into place.
pub fn write_private_file_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let staged = stage_private_temp_file(path, data, "private file")?;
    staged.commit(path, "private file")
}

/// Opens `path` without following symlinks (`O_NOFOLLOW` on Unix), verifies via `fstat` that the
/// opened descriptor is a regular file (rejecting symlinks, directories, FIFOs, sockets, and
/// devices), and reads at most `max_bytes` bytes.
pub fn read_bounded_regular_file_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let lmeta = fs::symlink_metadata(path)
        .with_context(|| format!("failed to stat file at {}", path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!("refusing to read symlink: {}", path.display());
    }
    if !lmeta.file_type().is_file() {
        bail!("path is not a regular file: {}", path.display());
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }

    let file = opts
        .open(path)
        .with_context(|| format!("failed to open file at {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat file at {}", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: {}", path.display());
    }

    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read file at {}", path.display()))?;
    if bytes.len() > max_bytes {
        bail!(
            "file at {} exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        );
    }
    Ok(bytes)
}

#[cfg(unix)]
fn read_private_key_bytes(key_path: &Path) -> Result<Zeroizing<Vec<u8>>> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};

    let lmeta = fs::symlink_metadata(key_path)
        .with_context(|| format!("failed to stat audit key file at {}", key_path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to read audit key from symlink: {}",
            key_path.display()
        );
    }

    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(key_path)
        .with_context(|| format!("failed to open audit key file at {}", key_path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat audit key file at {}", key_path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "audit key path is not a regular file: {}",
            key_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "audit key file at {} is owned by uid {} (expected euid {euid})",
            key_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if mode & 0o077 != 0 {
        bail!(
            "audit key file at {} has overly permissive mode {:04o} (expected no group or world access)",
            key_path.display(),
            mode
        );
    }
    // [R12-NS-M8] Reject any unsafe extended/POSIX ACL on the opened audit key descriptor.
    verify_no_unsafe_acl_on_fd(file.as_raw_fd(), key_path, "audit key file", false)?;

    let mut limited = file.take((MAX_AUDIT_KEY_FILE_BYTES as u64).saturating_add(1));
    let mut bytes = Zeroizing::new(Vec::new());
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read audit key file at {}", key_path.display()))?;
    if bytes.len() > MAX_AUDIT_KEY_FILE_BYTES {
        bail!(
            "audit key file at {} exceeds maximum size ({MAX_AUDIT_KEY_FILE_BYTES} bytes)",
            key_path.display()
        );
    }
    Ok(bytes)
}

#[cfg(not(unix))]
fn read_private_key_bytes(key_path: &Path) -> Result<Zeroizing<Vec<u8>>> {
    let lmeta = fs::symlink_metadata(key_path)
        .with_context(|| format!("failed to stat audit key file at {}", key_path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to read audit key from symlink: {}",
            key_path.display()
        );
    }
    let file = fs::File::open(key_path)
        .with_context(|| format!("failed to open audit key file at {}", key_path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat audit key file at {}", key_path.display()))?;
    if !meta.is_file() {
        bail!(
            "audit key path is not a regular file: {}",
            key_path.display()
        );
    }
    let mut limited = file.take((MAX_AUDIT_KEY_FILE_BYTES as u64).saturating_add(1));
    let mut bytes = Zeroizing::new(Vec::new());
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read audit key file at {}", key_path.display()))?;
    if bytes.len() > MAX_AUDIT_KEY_FILE_BYTES {
        bail!(
            "audit key file at {} exceeds maximum size ({MAX_AUDIT_KEY_FILE_BYTES} bytes)",
            key_path.display()
        );
    }
    Ok(bytes)
}

mod fault_injection {
    use super::*;

    #[cfg(test)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum GenerationFault {
        None,
        FailBeforeRenameIndex(usize),
        FailPostRenameDirSync,
        FailBeforeRenameIndexAndRollbackSync(usize),
        FailBeforeRenameIndexAndRollbackEinval(usize),
        FailBeforeRenameIndexAndTargetBecomesDir(usize, usize),
        FailManifestPreRename,
        FailManifestPostRenameSync,
        FailOpenSyncDir,
        SimulateCrashAfterRenameIndex(usize),
        SimulateSigkillAfterRenameIndex(usize),
        SimulateSigkillAfterStageIndex(usize),
        SimulateSigkillAfterBackupBeforeInFlight,
        SimulateSigkillAfterGenDirBeforeManifest,
        SimulateCrashBeforeTxUnlink,
        CreateTargetBeforeInstallIndex(usize),
        FailTxMarkerPostRenameSync,
        FailTxUnlinkOnRollback(usize),
        FailTxUnlinkSyncOnRollback(usize),
        FailTxUnlinkSyncOnCommit,
        FailBackupDirCleanupOnCommit,
        FailBackupDirCleanupOnRollback(usize),
    }

    #[cfg(not(test))]
    #[derive(Clone, Copy)]
    pub(super) enum GenerationFault {
        None,
    }

    #[cfg(all(test, unix))]
    impl GenerationFault {
        pub(super) fn before_open(self, dir_path: &Path) -> Result<()> {
            if self == GenerationFault::FailOpenSyncDir {
                bail!(
                    "injected open_dir_for_sync failure for generation target directory {}",
                    dir_path.display()
                );
            }
            Ok(())
        }

        pub(super) fn after_backup(self, disarm: impl FnOnce()) -> Result<()> {
            if self == GenerationFault::SimulateSigkillAfterBackupBeforeInFlight {
                // Simulate hard `SIGKILL` after syncing old-key backup copies and BEFORE transitioning
                // `.tx.json` from `Preparing` to `InFlight`! Disarm `backup_guard` so backups stay on
                // disk for `recover_stale_standalone_audit_tx` to clean up cleanly!
                disarm();
                bail!("simulated SIGKILL after creating backup key copies before InFlight marker");
            }
            Ok(())
        }

        pub(super) fn after_stage(self, idx: usize, label: &str) -> Result<()> {
            if self == GenerationFault::SimulateSigkillAfterStageIndex(idx) {
                return Err(anyhow!(
                    "simulated SIGKILL after staging {label} (index {idx}) before any rename"
                ));
            }
            Ok(())
        }

        pub(super) fn before_rename(
            self,
            idx: usize,
            files: &[(&Path, &[u8], &str)],
        ) -> Result<()> {
            let (target, _, label) = files[idx];
            if let GenerationFault::FailBeforeRenameIndexAndTargetBecomesDir(fail_idx, dir_idx) =
                self
                && idx == fail_idx
            {
                let dir_target = files[dir_idx].0;
                let _ = fs::remove_file(dir_target);
                let _ = fs::create_dir(dir_target);
                bail!(
                    "injected rename failure for {label} at {} (after replacing {} with directory)",
                    target.display(),
                    dir_target.display()
                );
            }
            if self == GenerationFault::FailBeforeRenameIndex(idx)
                || self == GenerationFault::FailBeforeRenameIndexAndRollbackSync(idx)
                || self == GenerationFault::FailBeforeRenameIndexAndRollbackEinval(idx)
                || self == GenerationFault::FailTxUnlinkOnRollback(idx)
                || self == GenerationFault::FailTxUnlinkSyncOnRollback(idx)
                || self == GenerationFault::FailBackupDirCleanupOnRollback(idx)
            {
                bail!(
                    "injected rename failure for {label} at {}",
                    target.display()
                );
            }
            if self == GenerationFault::CreateTargetBeforeInstallIndex(idx) {
                fs::write(target, b"concurrently-created-target")
                    .context("inject concurrent target creation")?;
            }
            Ok(())
        }

        pub(super) fn after_rename(self, idx: usize, label: &str) -> Result<()> {
            if self == GenerationFault::SimulateCrashAfterRenameIndex(idx)
                || self == GenerationFault::SimulateSigkillAfterRenameIndex(idx)
            {
                // Simulate hard process termination (`SIGKILL`) right after installing `idx`
                // without running in-process rollback (keeping `.tx.json` and `backup_dir`).
                return Err(anyhow!(
                    "simulated crash after installing {label} (index {idx})"
                ));
            }
            Ok(())
        }

        pub(super) fn before_sync(self) -> Result<()> {
            if self == GenerationFault::FailPostRenameDirSync {
                bail!("injected post-rename directory fsync failure");
            }
            Ok(())
        }

        pub(super) fn interrupted(
            self,
            staged: &mut [Option<StagedPrivateFile>],
            committed: bool,
        ) -> Result<bool> {
            // [R11-NS-M8 + R13-M7 + R14-M3] Test-only crash simulation: return immediately without
            // in-process rollback or tx-marker cleanup so recovery and direct-reader fail-closed paths can
            // be tested. `SimulateSigkillAfterStageIndex` / `SimulateSigkillAfterRenameIndex` disarm
            // `StagedPrivateFile::Drop` so remaining staged files stay on disk just like a real `SIGKILL`!
            if matches!(
                self,
                GenerationFault::SimulateCrashAfterRenameIndex(_)
                    | GenerationFault::SimulateSigkillAfterRenameIndex(_)
                    | GenerationFault::SimulateSigkillAfterStageIndex(_)
            ) && !committed
            {
                if matches!(
                    self,
                    GenerationFault::SimulateSigkillAfterRenameIndex(_)
                        | GenerationFault::SimulateSigkillAfterStageIndex(_)
                ) {
                    for st in staged.iter_mut().flatten() {
                        st.disarm_drop_for_sigkill_test();
                    }
                }
                return Ok(true);
            }
            if self == GenerationFault::SimulateCrashBeforeTxUnlink && committed {
                bail!("simulated crash after durable commit before unlinking transaction marker");
            }
            Ok(false)
        }

        pub(super) fn rollback_sync(self, backup_parent: &Path, rollback_errors: &mut Vec<String>) {
            if matches!(
                self,
                GenerationFault::FailBeforeRenameIndexAndRollbackSync(_)
            ) {
                rollback_errors.push("injected rollback directory fsync failure".to_string());
            }
            if matches!(
                self,
                GenerationFault::FailBeforeRenameIndexAndRollbackEinval(_)
            ) && let Err(re) = check_dir_sync_result(
                Err(io::Error::from_raw_os_error(libc::EINVAL)),
                backup_parent,
                "generation rollback directory",
            ) {
                rollback_errors.push(format!(
                    "fsync rollback directory {}: {re:#}",
                    backup_parent.display()
                ));
            }
        }

        pub(super) fn before_rollback_unlink(self, path: &Path) -> Result<()> {
            if matches!(self, GenerationFault::FailTxUnlinkOnRollback(_)) {
                return Err(anyhow!(
                    "injected transaction marker unlink failure on rollback for {}",
                    path.display()
                ));
            }
            Ok(())
        }

        pub(super) fn before_rollback_sync(self, path: &Path) -> Result<()> {
            if matches!(self, GenerationFault::FailTxUnlinkSyncOnRollback(_)) {
                return Err(anyhow!(
                    "injected transaction marker parent fsync failure on rollback for {}",
                    path.display()
                ));
            }
            Ok(())
        }

        pub(super) fn before_commit_marker_sync(self, tx_parent_path: &Path) -> Result<()> {
            if self == GenerationFault::FailTxUnlinkSyncOnCommit {
                bail!(
                    "injected transaction marker parent fsync failure after commit for {}",
                    tx_parent_path.display()
                );
            }
            Ok(())
        }

        pub(super) fn fail_marker_sync(self) -> bool {
            self == GenerationFault::FailTxMarkerPostRenameSync
        }

        pub(super) fn before_backup_cleanup(self, path: &Path, rollback: bool) -> Result<()> {
            if matches!(
                (rollback, self),
                (true, GenerationFault::FailBackupDirCleanupOnRollback(_))
                    | (false, GenerationFault::FailBackupDirCleanupOnCommit)
            ) {
                bail!(
                    "injected backup directory cleanup failure for {} (retaining transaction marker)",
                    path.display()
                );
            }
            Ok(())
        }
    }

    #[cfg(all(not(test), unix))]
    #[allow(unused_variables)]
    impl GenerationFault {
        pub(super) fn before_open(self, dir_path: &Path) -> Result<()> {
            Ok(())
        }

        pub(super) fn after_backup(self, disarm: impl FnOnce()) -> Result<()> {
            Ok(())
        }

        pub(super) fn after_stage(self, idx: usize, label: &str) -> Result<()> {
            Ok(())
        }

        pub(super) fn before_rename(
            self,
            idx: usize,
            files: &[(&Path, &[u8], &str)],
        ) -> Result<()> {
            Ok(())
        }

        pub(super) fn after_rename(self, idx: usize, label: &str) -> Result<()> {
            Ok(())
        }

        pub(super) fn before_sync(self) -> Result<()> {
            Ok(())
        }

        pub(super) fn interrupted(
            self,
            staged: &mut [Option<StagedPrivateFile>],
            committed: bool,
        ) -> Result<bool> {
            Ok(false)
        }

        pub(super) fn rollback_sync(self, backup_parent: &Path, rollback_errors: &mut Vec<String>) {
        }

        pub(super) fn before_rollback_unlink(self, path: &Path) -> Result<()> {
            Ok(())
        }

        pub(super) fn before_rollback_sync(self, path: &Path) -> Result<()> {
            Ok(())
        }

        pub(super) fn before_commit_marker_sync(self, tx_parent_path: &Path) -> Result<()> {
            Ok(())
        }

        pub(super) fn fail_marker_sync(self) -> bool {
            false
        }

        pub(super) fn before_backup_cleanup(self, path: &Path, rollback: bool) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Default)]
    pub(super) struct ReadHooks {
        #[cfg(test)]
        summary: Option<Box<dyn FnOnce()>>,
        #[cfg(test)]
        enc: Option<Box<dyn FnOnce()>>,
    }

    impl ReadHooks {
        pub(super) fn after_summary(&mut self) {
            #[cfg(test)]
            if let Some(hook) = self.summary.take() {
                hook();
            }
        }

        pub(super) fn skip_summary(&mut self) {
            #[cfg(test)]
            self.summary.take();
        }

        pub(super) fn after_enc(&mut self) {
            #[cfg(test)]
            if let Some(hook) = self.enc.take() {
                hook();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn read_direct_bundle_files(
        path: &Path,
        archive: &Path,
        key: &Path,
        summary: Option<Box<dyn FnOnce()>>,
        enc: Option<Box<dyn FnOnce()>>,
    ) -> Result<LockedGenerationBundle> {
        read_direct_bundle(path, archive, key, &mut ReadHooks { summary, enc })
    }

    #[cfg(test)]
    pub(super) fn read_verified_generation_bundle_inner(
        path: &Path,
        archive: &Path,
        key: &Path,
        summary: Option<Box<dyn FnOnce()>>,
    ) -> Result<LockedGenerationBundle> {
        read_verified_generation_bundle_with_hooks(path, archive, key, summary, None)
    }

    #[cfg(test)]
    pub(super) fn read_verified_generation_bundle_with_hooks(
        path: &Path,
        archive: &Path,
        key: &Path,
        summary: Option<Box<dyn FnOnce()>>,
        enc: Option<Box<dyn FnOnce()>>,
    ) -> Result<LockedGenerationBundle> {
        read_bundle(path, archive, key, ReadHooks { summary, enc })
    }

    #[cfg(test)]
    pub(super) fn read_verified_summary_receipt_inner(
        path: &Path,
        summary: Option<Box<dyn FnOnce()>>,
    ) -> Result<(PathBuf, Vec<u8>)> {
        read_summary(path, ReadHooks { summary, enc: None })
    }
}

// ============================================================================
// 7. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct TestTempDir(std::path::PathBuf);

    impl TestTempDir {
        fn new(prefix: &str) -> Self {
            let mut rnd = [0u8; 8];
            SystemRandom::new()
                .fill(&mut rnd)
                .expect("OS CSPRNG for test temp dir");
            let path = std::env::temp_dir().join(format!(
                "noldor-summary-{prefix}-{}-{}",
                std::process::id(),
                hex::encode(rnd)
            ));
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(&path)
                    .expect("create private test temp dir");
            }
            #[cfg(not(unix))]
            {
                fs::create_dir_all(&path).expect("create test temp dir");
            }
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_turn_entry(
        turn_index: u64,
        req_bytes: &[u8],
        resp_bytes: &[u8],
    ) -> LocalAuditTurnEntry {
        let req_zstd = zstd::encode_all(req_bytes, 3).expect("zstd encode req");
        let resp_zstd = zstd::encode_all(resp_bytes, 3).expect("zstd encode resp");
        let leaf = TurnLeafRecord {
            turn_index,
            request_line: "POST /v1/responses HTTP/1.1".to_string(),
            request_body_sha384: hex::encode(sha384_bytes(req_bytes)),
            response_body_sha384: hex::encode(sha384_bytes(resp_bytes)),
            canonical_model: "gpt-5.4".to_string(),
            reasoning_effort: "high".to_string(),
            tool_calls_digest_sha384: hex::encode(sha384_bytes(b"")),
        };
        LocalAuditTurnEntry {
            leaf,
            request_body_encoding: "identity".to_string(),
            request_body_zstd_b64: base64_encode(&req_zstd),
            response_body_zstd_b64: base64_encode(&resp_zstd),
        }
    }

    pub(crate) fn make_sample_summary(
        turns_count: usize,
        merkle_root: [u8; 48],
        initial_prompt: Option<&str>,
        final_output: Option<&str>,
    ) -> NoldorSummaryReceipt {
        let prompt_str = initial_prompt.unwrap_or("Write a Rust SHA-384 Merkle tree.");
        let output_str = final_output.unwrap_or("Here is the verified SHA-384 Merkle tree.");
        let host = "api.openai.com";
        let pure_single_user_turn = turns_count == 1;
        let assurance_tier = classify_assurance_tier(
            turns_count,
            false,
            true,
            pure_single_user_turn,
            true,
            true,
            true,
            false,
            host,
            None,
        );
        NoldorSummaryReceipt {
            protocol: SUMMARY_RECEIPT_PROTOCOL.to_string(),
            noldor_version: crate::VERSION.to_string(),
            assurance_tier,
            host: host.to_string(),
            conn_id: 7,
            timestamp_start_utc: "2026-12-09T04:00:00Z".to_string(),
            timestamp_end_utc: "2026-12-09T04:00:05Z".to_string(),
            tls_version: "TLSv1.3".to_string(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
            key_exchange_group: "X25519MLKEM768".to_string(),
            base_ot: "Hybrid-ML-KEM-1024+ChouOrlandi".to_string(),
            signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
            server_cert_leaf_sha384: hex::encode(sha384_bytes(b"server-leaf-cert")),
            turns_count,
            models_used: vec!["gpt-5.4".to_string()],
            min_reasoning_effort: Some("high".to_string()),
            policy_verified: true,
            strict_anti_forcing_ok: true,
            pure_single_user_turn,
            all_turns_completed_2xx: true,
            had_session_abort_or_error: false,
            chain_verified: true,
            anti_body_tamper_ok: true,
            anti_body_tamper_mode: Some(BODY_INTEGRITY_MODE_PREVENTIVE_ZK.to_string()),
            strict_body_zk_all_turns: Some(true),
            tool_calls_seen: None,
            audio_request: None,
            prompt_inputs: None,
            gemini_continuations: None,
            review_tools_sha384: None,
            tools_seen: Some(false),
            commit_before_decrypt: true,
            verifier_require_commit_before_decrypt: true,
            zero_retention: true,
            task_id: Some("task-zero-retention-01".to_string()),
            account_nullifier_sha384: Some(hex::encode(sha384_bytes(b"nullifier-01"))),
            nullifier_source: Some("zk-jwt-sub".to_string()),
            initial_prompt_sha384: hex::encode(sha384_bytes(prompt_str.as_bytes())),
            initial_prompt_text: initial_prompt.map(str::to_owned),
            final_output_sha384: hex::encode(sha384_bytes(output_str.as_bytes())),
            final_output_text: final_output.map(str::to_owned),
            transcript_merkle_root_sha384: hex::encode(merkle_root),
            repo_commit_sha: None,
            tee_attestation: None,
        }
    }

    #[test]
    fn gemini_checkpoint_replay_checks_each_leaf_and_only_yields_answers() -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let host = "daily-cloudcode-pa.googleapis.com";
        let model = crate::gemini::MODEL;
        let base = serde_json::json!({"model":model,"project":"fixture","request":{
            "contents":[{"role":"user","parts":[{"text":"Name a shape."}]}],
            "generationConfig":{"thinkingConfig":{"thinkingLevel":100}}
        }});
        let entry = |index, req: &serde_json::Value, cand: serde_json::Value| {
            let data = serde_json::json!({"response":{"modelVersion":model,"candidates":[cand]}});
            let wire = format!("data: {data}\n\n");
            let mut turn =
                make_turn_entry(index, &serde_json::to_vec(req).unwrap(), wire.as_bytes());
            turn.leaf.request_line = format!("POST {} HTTP/1.1", crate::gemini::STREAM);
            turn.leaf.canonical_model = model.into();
            turn
        };
        let first = entry(
            2,
            &base,
            serde_json::json!({"index":0,"content":{"role":"model",
            "parts":[{"thought":true,"text":"deciding"}]},
            "finishReason":"CONTINUATION","continuationToken":"apricot"}),
        );
        for (token, count, valid) in [
            ("apricot", 1, true),
            ("plum", 1, false),
            ("apricot", 2, false),
        ] {
            let mut resumed = base.clone();
            resumed["request"]["continuationToken"] = token.into();
            let last = entry(
                4,
                &resumed,
                serde_json::json!({"index":0,
                "content":{"role":"model","parts":[{"text":"oval"}]},"finishReason":"STOP"}),
            );
            let turns = vec![first.clone(), last];
            let root = compute_merkle_root_sha384(
                &turns
                    .iter()
                    .map(|entry| compute_turn_leaf_sha384(&entry.leaf))
                    .collect::<Vec<_>>(),
            );
            let mut payload = make_sample_summary(2, root, Some("Name a shape."), Some("oval"));
            payload.host = host.into();
            payload.models_used = vec![model.into()];
            payload.gemini_continuations = Some(count);
            payload.tool_calls_seen = Some(false);
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                conn_id: payload.conn_id,
                host: host.into(),
                turns,
            };
            let signed = SignedSummaryReceipt::sign(payload, &keys)?;
            if count == 2 {
                assert!(signed.verify(Some(&vk)).is_err());
                continue;
            }
            let verified = verify_summary_for_reveal(&signed, Some(&vk))?;
            let mut answers = vec![];
            let result = verified.verify_archive_with_outputs(&archive, |body| {
                answers.push(crate::protocol::extract_assistant_text_from_response(body));
                Ok(())
            });
            if valid {
                assert_eq!(result?, 2);
                assert_eq!(answers, ["oval"]);
                let mut edited = signed.clone();
                edited.payload.gemini_continuations = None;
                assert!(edited.verify(Some(&vk)).is_err());
            } else {
                assert!(result.is_err());
                assert!(answers.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn websocket_audio_follow_up_binds_each_revealed_answer() -> Result<()> {
        for fourth in [false, true] {
            verify_audio_turns(fourth)?;
        }
        Ok(())
    }

    fn verify_audio_turns(fourth: bool) -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let requests = crate::audio_request::tests::continuation_turns();
        let count = if fourth { 4 } else { 3 };
        let mut session = crate::audio_request::AudioSession::default();
        let mut turns = Vec::new();
        let task = Some(if fourth { "audio-v4:illustration" } else { "audio-v3:illustration" });
        let line = "WS /backend-api/codex/responses HTTP/1.1";
        for (index, (request, answer)) in requests[..count].iter().zip(["Stripe", "Reed", "Three", "Coda"]).enumerate() {
            let response = serde_json::json!({"type":"response.completed","response":{
                "id":format!("resp_{}", index + 1),"model":"test-model","status":"completed",
                "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":answer}]}]
            }});
            let mut entry = make_turn_entry(index as u64 + 1, &serde_json::to_vec(request)?, &serde_json::to_vec(&response)?);
            entry.leaf.request_line = line.into();
            turns.push(entry);
            session.record(index, task, "chatgpt.com", line, Some(request), &hex::encode(sha384_bytes(answer.as_bytes())));
        }
        let root = compute_merkle_root_sha384(&turns.iter().map(|t| compute_turn_leaf_sha384(&t.leaf)).collect::<Vec<_>>());
        let mut payload = make_sample_summary(count, root, requests[0]["input"][1]["content"][0]["text"].as_str(),
            Some(if fourth { "Coda" } else { "Three" }));
        payload.host = "chatgpt.com".into();
        payload.task_id = task.map(str::to_owned);
        payload.initial_prompt_text = None;
        payload.final_output_text = None;
        payload.tool_calls_seen = Some(false);
        payload.audio_request = Some(session.evidence(true).unwrap().clone());
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id: payload.conn_id,
            host: payload.host.clone(),
            turns,
        };
        let signed = SignedSummaryReceipt::sign(payload.clone(), &keys)?;
        let all = [1, 2, 3, 4];
        for indices in all[..count].chunks(1).chain(std::iter::once(&all[..count])) {
            let bundle = reveal_turns_from_archive(&signed, &archive, indices)?;
            assert_eq!(verify_revealed_turns(&signed, &bundle, Some(&vk))?, indices.len());
        }
        let mut truncated = payload.clone();
        truncated.turns_count = 2;
        assert!(SignedSummaryReceipt::sign(truncated, &keys)?.verify(Some(&vk)).is_err());
        if fourth {
            let bundle = reveal_turns_from_archive(&signed, &archive, &[3])?;
            let mut tampered = payload.clone();
            let follow = tampered.audio_request.as_mut().unwrap().handoff.as_mut().unwrap().follow_up.as_mut().unwrap();
            follow.continuation.as_mut().unwrap().output_sha384 = "a".repeat(96);
            let changed = SignedSummaryReceipt::sign(tampered, &keys)?;
            assert!(verify_revealed_turns(&changed, &bundle, Some(&vk)).is_err());
        }
        let bundle = reveal_turns_from_archive(&signed, &archive, &[2])?;
        let handoff = payload.audio_request.as_mut().unwrap().handoff.as_mut().unwrap();
        handoff.follow_up.as_mut().unwrap().audio_output_sha384 = "f".repeat(96);
        let changed = SignedSummaryReceipt::sign(payload, &keys)?;
        assert!(verify_revealed_turns(&changed, &bundle, Some(&vk)).is_err());
        Ok(())
    }

    #[test]
    fn two_turn_audio_proof_supports_private_selective_audits() -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let (a, b) = crate::audio_request::tests::pair();
        let mut audio = crate::audio_request::AudioSession::default();
        let mut turns = Vec::new();
        let task = Some("audio-v2:illustration");
        let line = "POST /backend-api/codex/responses HTTP/1.1";
        for (index, (request, answer)) in [(&a, "Stripe"), (&b, "Diagonal")].into_iter().enumerate() {
            let response = serde_json::json!({"choices":[{"message":{"role":"assistant","content":answer}}]});
            let mut entry = make_turn_entry(
                index as u64 + 1, &serde_json::to_vec(request)?, &serde_json::to_vec(&response)?,
            );
            entry.leaf.request_line = line.into();
            turns.push(entry);
            audio.record(index, task, "chatgpt.com", line, Some(request), &hex::encode(sha384_bytes(answer.as_bytes())));
        }
        let root = compute_merkle_root_sha384(&turns.iter().map(|t| compute_turn_leaf_sha384(&t.leaf)).collect::<Vec<_>>());
        let mut payload = make_sample_summary(2, root, a["input"][1]["content"][0]["text"].as_str(), Some("Diagonal"));
        payload.host = "chatgpt.com".into();
        payload.task_id = task.map(str::to_owned);
        payload.initial_prompt_text = None;
        payload.final_output_text = None;
        payload.tool_calls_seen = Some(false);
        payload.audio_request = Some(audio.evidence(true).unwrap().clone());
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id: payload.conn_id,
            host: payload.host.clone(),
            turns,
        };
        let signed = SignedSummaryReceipt::sign(payload.clone(), &keys)?;
        for indices in [&[1][..], &[2], &[1, 2]] {
            let bundle = reveal_turns_from_archive(&signed, &archive, indices)?;
            assert_eq!(verify_revealed_turns(&signed, &bundle, Some(&vk))?, indices.len());
        }
        let mut single = payload.clone();
        single.turns_count = 1;
        assert!(SignedSummaryReceipt::sign(single, &keys)?.verify(Some(&vk)).is_err());
        let mut legacy = payload.clone();
        legacy.task_id = Some("audio-v1:illustration".into());
        assert!(SignedSummaryReceipt::sign(legacy, &keys)?.verify(Some(&vk)).is_err());
        let bundle = reveal_turns_from_archive(&signed, &archive, &[2])?;
        let handoff = payload.audio_request.as_mut().unwrap().handoff.as_mut().unwrap();
        handoff.audio_prompt_sha384 = "f".repeat(96);
        let changed = SignedSummaryReceipt::sign(payload, &keys)?;
        assert!(verify_revealed_turns(&changed, &bundle, Some(&vk)).is_err());
        Ok(())
    }

    #[test]
    fn prompt_inputs_bind_order_size_question_and_answer() -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let request = crate::audio_request::tests::ordered_prompt();
        let (inputs, text) = crate::audio_request::prompt_commitment(&request).unwrap();
        let response = serde_json::json!({"type":"response.completed","response":{
            "id":"resp_1","model":"test-model","status":"completed",
            "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Pulse"}]}]
        }});
        let mut entry = make_turn_entry(1, &serde_json::to_vec(&request)?, &serde_json::to_vec(&response)?);
        entry.leaf.request_line = "WS /backend-api/codex/responses HTTP/1.1".into();
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let mut payload = make_sample_summary(1, root, Some(text), Some("Pulse"));
        payload.host = "chatgpt.com".into();
        payload.task_id = Some(format!("prompt-v1:{}", "c".repeat(64)));
        payload.pure_single_user_turn = false;
        payload.assurance_tier = AssuranceTier::ApiProvenance;
        payload.tool_calls_seen = Some(false);
        payload.initial_prompt_text = None;
        payload.final_output_text = None;
        payload.prompt_inputs = Some(inputs);
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id: payload.conn_id,
            host: payload.host.clone(),
            turns: vec![entry],
        };
        let signed = SignedSummaryReceipt::sign(payload.clone(), &keys)?;
        let bundle = reveal_turns_from_archive(&signed, &archive, &[1])?;
        assert_eq!(verify_revealed_turns(&signed, &bundle, Some(&vk))?, 1);
        let verified = verify_summary_for_reveal(&signed, Some(&vk))?;
        assert_eq!(verified.verify_archive(&archive)?, 1);
        for change in 0..8 {
            let mut bad = payload.clone();
            let evidence = bad.prompt_inputs.as_mut().unwrap();
            match change {
                0 => evidence.attachments.swap(0, 1),
                1 => evidence.attachments[0].bytes += 1,
                2 => evidence.single_use = false,
                3 => bad.prompt_inputs = None,
                4 => bad.task_id = Some("another-task".into()),
                5 => bad.initial_prompt_sha384 = "f".repeat(96),
                6 => bad.final_output_sha384 = "e".repeat(96),
                _ => bad.turns_count = 2,
            }
            let altered = SignedSummaryReceipt::sign(bad, &keys)?;
            assert!(verify_revealed_turns(&altered, &bundle, Some(&vk)).is_err());
            let result = verify_summary_for_reveal(&altered, Some(&vk))
                .and_then(|v| v.verify_archive(&archive));
            assert!(result.is_err());
        }
        Ok(())
    }

    #[test]
    fn audio_request_is_signed_and_checked_against_the_revealed_turn() -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let request = crate::audio_request::tests::example();
        let prompt = request["input"][1]["content"][1]["text"].as_str();
        let mut entry = make_turn_entry(
            1,
            &serde_json::to_vec(&request)?,
            br#"{"choices":[{"message":{"role":"assistant","content":"Oval"}}]}"#,
        );
        entry.leaf.request_line = "POST /backend-api/codex/responses HTTP/1.1".into();
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let mut payload = make_sample_summary(1, root, prompt, Some("Oval"));
        payload.host = "chatgpt.com".into();
        payload.task_id = Some("audio-v1:fixture".into());
        payload.pure_single_user_turn = false;
        payload.assurance_tier = AssuranceTier::ApiProvenance;
        payload.tool_calls_seen = Some(false);
        payload.initial_prompt_text = None;
        payload.final_output_text = None;
        payload.audio_request = crate::audio_request::commitment(
            payload.task_id.as_deref(), &payload.host, &entry.leaf.request_line, Some(&request),
        );
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id: payload.conn_id,
            host: payload.host.clone(),
            turns: vec![entry],
        };
        let signed = SignedSummaryReceipt::sign(payload.clone(), &keys)?;
        let bundle = reveal_turns_from_archive(&signed, &archive, &[1])?;
        assert_eq!(verify_revealed_turns(&signed, &bundle, Some(&vk))?, 1);
        let verified = verify_summary_for_reveal(&signed, Some(&vk))?;
        assert_eq!(verified.verify_archive(&archive)?, 1);
        let mut stripped = signed.clone();
        stripped.payload.audio_request = None;
        assert!(stripped.verify(Some(&vk)).is_err());
        payload.audio_request.as_mut().unwrap().context_sha384 = "0".repeat(96);
        let inconsistent = SignedSummaryReceipt::sign(payload, &keys)?;
        assert!(verify_revealed_turns(&inconsistent, &bundle, Some(&vk)).is_err());
        let verified = verify_summary_for_reveal(&inconsistent, Some(&vk))?;
        assert!(verified.verify_archive(&archive).is_err());
        Ok(())
    }

    #[test]
    fn v041_audit_reveal_checks_negative_tool_activity_against_both_bodies() -> Result<()> {
        use serde_json::json;
        let keys = PqDualKeypair::generate()?;
        let vk = keys.verifying_key();
        let messages = json!([{"role":"user","content":"Describe the reef."}]);
        let plain =
            json!({"choices":[{"message":{"role":"assistant","content":"Shallow water."}}]});
        let mut cited = plain.clone();
        cited["choices"][0]["message"]["annotations"] = json!([{"type":"url_citation"}]);
        for (request, response, accepted) in [
            (json!({"messages":messages}), &plain, true),
            (json!({"messages":messages}), &cited, false),
            (
                json!({"model":"gpt-4o-search-preview","messages":messages}),
                &plain,
                false,
            ),
            (
                json!({"web_search_options":{},"messages":messages}),
                &plain,
                false,
            ),
        ] {
            let mut wire_request = serde_json::to_vec(&request)?;
            if accepted || request.get("model").is_some() {
                // The reveal contains wire bytes and no Content-Encoding header.
                for _ in 0..2 {
                    wire_request = zstd::encode_all(wire_request.as_slice(), 1)?;
                }
            }
            let mut entry = make_turn_entry(1, &wire_request, &serde_json::to_vec(response)?);
            entry.leaf.request_line = "POST /v1/chat/completions HTTP/1.1".into();
            assert_eq!(
                entry.leaf.tool_calls_digest_sha384,
                empty_tool_calls_digest_sha384_hex()
            );
            let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
            let mut summary = make_sample_summary(1, root, None, None);
            summary.tool_calls_seen = Some(false);
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                conn_id: summary.conn_id,
                host: summary.host.clone(),
                turns: vec![entry],
            };
            let signed = SignedSummaryReceipt::sign(summary, &keys)?;
            let bundle = reveal_turns_from_archive(&signed, &archive, &[1])?;
            let private = verify_summary_for_reveal(&signed, Some(&vk))?.verify_archive(&archive);
            for result in [private, verify_revealed_turns(&signed, &bundle, Some(&vk))] {
                if accepted {
                    assert_eq!(result?, 1);
                } else {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("tool_calls_seen=false")
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn private_audit_errors_omit_request_fields() -> Result<()> {
        let keys = PqDualKeypair::generate()?;
        let bad_json = br#"{"sample_field":1,"sample_field":2}"#;
        let entry = make_turn_entry(1, bad_json, b"{}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let mut payload = make_sample_summary(1, root, None, None);
        payload.tool_calls_seen = Some(false);
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id: payload.conn_id,
            host: payload.host.clone(),
            turns: vec![entry],
        };
        let signed = SignedSummaryReceipt::sign(payload, &keys)?;
        let verified = verify_summary_for_reveal(&signed, Some(&keys.verifying_key()))?;
        let error = verified.verify_archive(&archive).unwrap_err();
        assert_eq!(format!("{error:#}"), "invalid request JSON for turn #0");
        Ok(())
    }

    #[test]
    fn v041_optional_activity_roundtrips_legacy_and_inspected_receipts() {
        let mut receipt = make_sample_summary(1, [42; 48], None, None);
        for claim in [None, Some(false), Some(true)] {
            receipt.tool_calls_seen = claim;
            let json = serde_json::to_value(&receipt).unwrap();
            assert_eq!(
                json.get("tool_calls_seen")
                    .and_then(serde_json::Value::as_bool),
                claim
            );
            assert_eq!(
                serde_json::from_value::<NoldorSummaryReceipt>(json)
                    .unwrap()
                    .tool_calls_seen,
                claim
            );
        }
    }

    #[test]
    fn v6_public_summary_field_set() -> Result<()> {
        let mut receipt = make_sample_summary(1, [2; 48], Some("input"), Some("output"));
        receipt.repo_commit_sha = Some("ab".repeat(20));
        receipt.tee_attestation = Some(crate::tee::TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: String::new(),
            pcr0_hex: String::new(),
            binding_sha384_hex: String::new(),
        });
        let value = serde_json::to_value(receipt)?;
        let keys = value.as_object().unwrap();
        let expected = [
            "protocol",
            "noldor_version",
            "assurance_tier",
            "host",
            "conn_id",
            "timestamp_start_utc",
            "timestamp_end_utc",
            "tls_version",
            "cipher_suite",
            "key_exchange_group",
            "base_ot",
            "signature_scheme",
            "server_cert_leaf_sha384",
            "turns_count",
            "models_used",
            "min_reasoning_effort",
            "policy_verified",
            "strict_anti_forcing_ok",
            "pure_single_user_turn",
            "all_turns_completed_2xx",
            "had_session_abort_or_error",
            "chain_verified",
            "anti_body_tamper_ok",
            "anti_body_tamper_mode",
            "strict_body_zk_all_turns",
            "tools_seen",
            "commit_before_decrypt",
            "verifier_require_commit_before_decrypt",
            "zero_retention",
            "task_id",
            "account_nullifier_sha384",
            "nullifier_source",
            "initial_prompt_sha384",
            "initial_prompt_text",
            "final_output_sha384",
            "final_output_text",
            "transcript_merkle_root_sha384",
            "repo_commit_sha",
            "tee_attestation",
        ];
        assert_eq!(keys.len(), expected.len());
        for field in expected {
            assert!(keys.contains_key(field), "missing {field}");
        }
        Ok(())
    }

    #[test]
    fn test_is_valid_repo_commit_or_digest() {
        let sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let sha1_upper = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678";
        let sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let oci_sha256 = format!("sha256:{sha256}");
        let oci_sha384 = format!("sha384:{}", "ab".repeat(48));

        assert!(is_valid_repo_commit_or_digest(sha1));
        assert!(is_valid_repo_commit_or_digest(sha1_upper));
        assert!(is_valid_repo_commit_or_digest(sha256));
        assert!(is_valid_repo_commit_or_digest(&oci_sha256));
        assert!(is_valid_repo_commit_or_digest(&oci_sha384));

        // Arbitrary strings, short hashes, whitespace, wrong prefixes/lengths, non-hex MUST fail.
        let bad_cases = vec![
            "".to_string(),
            "   ".to_string(),
            "fake".to_string(),
            "x".to_string(),
            "deadbeef".to_string(),
            "abc1234".to_string(),
            "sha256:abcdef".to_string(),
            format!(" {sha1}"),
            format!("{sha1} "),
            format!("{sha1}\n"),
            sha1[..39].to_string(),
            format!("{sha1}a"),
            format!("{}g", &sha1[..39]),
            sha256[..63].to_string(),
            format!("{sha256}0"),
            format!("sha256:{}", &sha256[..63]),
            format!("sha256:{sha256}0"),
            format!("SHA256:{sha256}"),
            format!("sha384:{sha256}"),
            format!("sha384:{}", "ab".repeat(47)),
            format!("sha384:{}z", "a".repeat(95)),
        ];
        for bad in &bad_cases {
            assert!(
                !is_valid_repo_commit_or_digest(bad),
                "expected invalid repo commit / digest to be rejected: {bad:?}"
            );
        }
    }

    #[test]
    fn test_classify_assurance_tier_all_three_tiers() {
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let valid_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let valid_oci_sha256 = format!("sha256:{valid_sha256}");
        let valid_oci_sha384 = format!("sha384:{}", "cd".repeat(48));

        // PureInference: 1 turn, zero tools, strict anti-forcing OK, pure single user turn,
        // all turns 2xx, chain verified, anti-body-tamper OK, no abort/error, known LLM host.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::PureInference
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.anthropic.com",
                Some(valid_sha1)
            ),
            AssuranceTier::PureInference
        );

        // Any failed PureInference precondition with a valid commit downgrades to PinnedSandbox.
        assert_eq!(
            classify_assurance_tier(
                3,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::PinnedSandbox
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                true,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha256.as_str())
            ),
            AssuranceTier::PinnedSandbox
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha384.as_str())
            ),
            AssuranceTier::PinnedSandbox
        );
        // Output forcing (`strict_anti_forcing_ok=false`), non-2xx turns, or session abort/error
        // CANNOT claim PinnedSandbox even with a valid commit digest.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                false,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha384.as_str())
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                false,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                true,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        // Unknown host CANNOT be PureInference OR PinnedSandbox, even with 1 turn, no tools, & valid commit.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "evil.example.com",
                Some(valid_sha256)
            ),
            AssuranceTier::ApiProvenance
        );
        // Non-2xx, non-single-user turn, or session abort/error CANNOT be PureInference.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                false,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                true,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );

        // ApiProvenance: fallback when no valid commit, 0 turns, or integrity checks fail.
        assert_eq!(
            classify_assurance_tier(
                2,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                true,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some("deadbeef")
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                false,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some("   ")
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                0,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                false,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                false,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );

        // Ordering, Display, as_str, and kebab-case serde round-trip.
        assert!(AssuranceTier::ApiProvenance < AssuranceTier::PinnedSandbox);
        assert!(AssuranceTier::PinnedSandbox < AssuranceTier::PureInference);
        assert_eq!(AssuranceTier::ApiProvenance.as_str(), "api-provenance");
        assert_eq!(AssuranceTier::PinnedSandbox.as_str(), "pinned-sandbox");
        assert_eq!(AssuranceTier::PureInference.as_str(), "pure-inference");
        assert_eq!(format!("{}", AssuranceTier::PureInference), "pure-inference");
        assert_eq!(
            serde_json::to_string(&AssuranceTier::PinnedSandbox).unwrap(),
            "\"pinned-sandbox\""
        );
        assert_eq!(
            serde_json::from_str::<AssuranceTier>("\"api-provenance\"").unwrap(),
            AssuranceTier::ApiProvenance
        );
    }

    #[test]
    fn test_merkle_tree_sizes_0_through_13_and_proofs() {
        // Empty tree uses dedicated empty domain hash.
        assert_eq!(
            compute_merkle_root_sha384(&[]),
            sha384_bytes(b"noldor/empty-merkle/v1")
        );
        assert!(compute_merkle_proof(&[], 0).is_err());

        // Exhaustively verify EVERY size 1..=13 (covering odd, even, powers of 2, and non-powers of 2)
        // and EVERY leaf index 0..size.
        for size in 1..=13usize {
            let leaves: Vec<[u8; 48]> = (0..size)
                .map(|i| {
                    let entry = make_turn_entry(
                        (i + 1) as u64,
                        format!("{{\"prompt\":\"req-{size}-{i}\"}}").as_bytes(),
                        format!("{{\"output\":\"resp-{size}-{i}\"}}").as_bytes(),
                    );
                    compute_turn_leaf_sha384(&entry.leaf)
                })
                .collect();

            let root = compute_merkle_root_sha384(&leaves);
            if size == 1 {
                assert_eq!(root, leaves[0], "single-leaf tree root must equal leaf[0]");
            }
            assert!(
                compute_merkle_proof(&leaves, size).is_err(),
                "out-of-bounds leaf index must fail for size={size}"
            );

            for (idx, leaf) in leaves.iter().enumerate() {
                let proof = compute_merkle_proof(&leaves, idx)
                    .unwrap_or_else(|e| panic!("proof failed for size={size}, idx={idx}: {e}"));
                assert_eq!(proof.leaf_index, idx);
                assert_eq!(proof.total_leaves, size);
                assert!(
                    verify_merkle_proof(leaf, &proof, &root),
                    "Merkle proof failed verification for size={size}, idx={idx}"
                );
            }
        }

        // CVE-2012-2459 guard: [A, B, C] MUST NOT collide with [A, B, C, C].
        let l0 = sha384_bytes(b"leaf-a");
        let l1 = sha384_bytes(b"leaf-b");
        let l2 = sha384_bytes(b"leaf-c");
        assert_ne!(
            compute_merkle_root_sha384(&[l0, l1, l2]),
            compute_merkle_root_sha384(&[l0, l1, l2, l2]),
            "odd-node promotion must prevent trailing-leaf duplication collisions"
        );
    }

    #[test]
    fn test_streaming_merkle_frontier_matches_batch_root_small_and_boundary_counts() {
        let mut frontier = StreamingMerkleFrontier::new();
        assert!(frontier.is_empty());
        assert_eq!(frontier.len(), 0);
        assert_eq!(frontier.last_leaf(), None);

        // n = 0: empty domain-separated root.
        let empty_expected = compute_merkle_root_sha384(&[]);
        assert_eq!(frontier.root(), empty_expected);
        assert_eq!(frontier.root_hex(), hex::encode(empty_expected));

        // Deterministic distinct leaves for every index 0..MAX_SUMMARY_TURNS.
        let leaves: Vec<[u8; 48]> = (0..MAX_SUMMARY_TURNS)
            .map(|i| sha384_bytes(&(i as u64).to_be_bytes()))
            .collect();

        // Exhaustively verify EVERY size n in 1..=512 (and idempotence of non-mutating root()).
        for n in 1..=512usize {
            let leaf = leaves[n - 1];
            frontier.push(leaf).expect("push within capacity");
            assert_eq!(frontier.len(), n);
            assert!(!frontier.is_empty());
            assert_eq!(frontier.last_leaf(), Some(leaf));

            let expected = compute_merkle_root_sha384(&leaves[..n]);
            let root = frontier.root();
            assert_eq!(
                root, expected,
                "StreamingMerkleFrontier root mismatch at n={n}"
            );
            assert_eq!(
                frontier.root(),
                root,
                "StreamingMerkleFrontier::root must be non-mutating at n={n}"
            );
            assert_eq!(
                frontier.root_hex(),
                hex::encode(expected),
                "StreamingMerkleFrontier root_hex mismatch at n={n}"
            );
        }

        // Verify power-of-two +/- 1 boundaries up to MAX_SUMMARY_TURNS.
        let milestones = [
            513usize, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
            16_383, 16_384,
        ];
        let mut next_idx = 512usize;
        for target in milestones {
            while next_idx < target {
                frontier
                    .push(leaves[next_idx])
                    .expect("push within capacity");
                next_idx += 1;
            }
            assert_eq!(frontier.len(), target);
            assert_eq!(frontier.last_leaf(), Some(leaves[target - 1]));
            let expected = compute_merkle_root_sha384(&leaves[..target]);
            assert_eq!(
                frontier.root(),
                expected,
                "StreamingMerkleFrontier root mismatch at n={target}"
            );
            assert_eq!(frontier.root_hex(), hex::encode(expected));
        }

        // CVE-2012-2459 guard on StreamingMerkleFrontier: [A, B, C] != [A, B, C, C].
        let mut f3 = StreamingMerkleFrontier::new();
        let mut f4 = StreamingMerkleFrontier::new();
        for leaf in [leaves[0], leaves[1], leaves[2]] {
            f3.push(leaf).unwrap();
            f4.push(leaf).unwrap();
        }
        f4.push(leaves[2]).unwrap();
        assert_ne!(f3.root(), f4.root());
    }

    #[test]
    fn test_merkle_proof_rejects_tampering() {
        let leaves: Vec<[u8; 48]> = (0..7usize)
            .map(|i| {
                let entry = make_turn_entry(
                    (i + 1) as u64,
                    format!("req-{i}").as_bytes(),
                    format!("resp-{i}").as_bytes(),
                );
                compute_turn_leaf_sha384(&entry.leaf)
            })
            .collect();
        let root = compute_merkle_root_sha384(&leaves);
        let proof = compute_merkle_proof(&leaves, 3).expect("proof for idx 3 of 7");
        assert!(verify_merkle_proof(&leaves[3], &proof, &root));

        // 1. Tampered leaf
        let mut bad_leaf = leaves[3];
        bad_leaf[0] ^= 0x01;
        assert!(!verify_merkle_proof(&bad_leaf, &proof, &root));

        // 2. Tampered sibling hash
        let mut bad_sibling = proof.clone();
        let mut sib_bytes = decode_sha384_hex(&bad_sibling.steps[0].sibling_sha384_hex).unwrap();
        sib_bytes[47] ^= 0x80;
        bad_sibling.steps[0].sibling_sha384_hex = hex::encode(sib_bytes);
        assert!(!verify_merkle_proof(&leaves[3], &bad_sibling, &root));

        // 3. Flipped sibling orientation
        let mut bad_orient = proof.clone();
        bad_orient.steps[0].sibling_is_left = !bad_orient.steps[0].sibling_is_left;
        assert!(!verify_merkle_proof(&leaves[3], &bad_orient, &root));

        // 4. Tampered root
        let mut bad_root = root;
        bad_root[12] ^= 0xff;
        assert!(!verify_merkle_proof(&leaves[3], &proof, &bad_root));

        // 5. Wrong leaf_index / total_leaves
        let mut bad_index = proof.clone();
        bad_index.leaf_index = 2;
        assert!(!verify_merkle_proof(&leaves[3], &bad_index, &root));

        let mut bad_total_short = proof.clone();
        bad_total_short.total_leaves = 4;
        assert!(!verify_merkle_proof(&leaves[3], &bad_total_short, &root));

        let mut bad_total_tall = proof.clone();
        bad_total_tall.total_leaves = 9;
        assert!(!verify_merkle_proof(&leaves[3], &bad_total_tall, &root));

        // Promoted rightmost leaf (idx 6 of 7) MUST reject total_leaves=8 (where idx 6 is not promoted).
        let proof_last = compute_merkle_proof(&leaves, 6).expect("proof for idx 6 of 7");
        assert!(verify_merkle_proof(&leaves[6], &proof_last, &root));
        let mut bad_total_last = proof_last;
        bad_total_last.total_leaves = 8;
        assert!(!verify_merkle_proof(&leaves[6], &bad_total_last, &root));

        // 6. Extra trailing step / truncated steps
        let mut extra_step = proof.clone();
        extra_step.steps.push(MerkleProofStep {
            sibling_sha384_hex: hex::encode([0u8; 48]),
            sibling_is_left: false,
        });
        assert!(!verify_merkle_proof(&leaves[3], &extra_step, &root));

        let mut short_steps = proof.clone();
        short_steps.steps.pop();
        assert!(!verify_merkle_proof(&leaves[3], &short_steps, &root));

        // 7. Non-canonical uppercase hex in sibling step
        let mut upper_step = proof.clone();
        upper_step.steps[0].sibling_sha384_hex =
            upper_step.steps[0].sibling_sha384_hex.to_ascii_uppercase();
        assert!(!verify_merkle_proof(&leaves[3], &upper_step, &root));
    }

    #[test]
    fn test_signed_summary_receipt_sign_verify_and_tamper_checks() {
        let kp1 = PqDualKeypair::generate().expect("generate keypair 1");
        let kp2 = PqDualKeypair::generate().expect("generate keypair 2");
        let vk1 = kp1.verifying_key();
        let vk2 = kp2.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hello\"}", b"{\"output\":\"world\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);

        // 1. Valid sign + verify with embedded text + JSON round-trip.
        let payload = make_sample_summary(1, root, Some("hello prompt"), Some("world output"));
        let signed = SignedSummaryReceipt::sign(payload.clone(), &kp1).expect("sign summary");

        let verified = signed.verify(Some(&vk1)).expect("verify pinned vk");
        assert_eq!(verified.verifier_fingerprint_sha384, vk1.fingerprint_sha384_hex());
        assert_eq!(verified.merkle_root_sha384, root);
        assert_eq!(verified.merkle_root_sha384_hex(), hex::encode(root));

        let json = serde_json::to_vec(&signed).expect("serialize SignedSummaryReceipt");
        let parsed: SignedSummaryReceipt =
            serde_json::from_slice(&json).expect("deserialize SignedSummaryReceipt");
        assert_eq!(parsed.verify(None).expect("verify unpinned"), verified);

        // 2. Domain separation: signature MUST NOT verify against raw JSON (single-turn domain).
        let raw_json = serde_json::to_vec(&signed.payload).unwrap();
        assert_eq!(raw_json[0], b'{');
        assert!(
            vk1.verify(
                &raw_json,
                &PqDualSignature {
                    mldsa87_sig_hex: signed.mldsa87_sig_hex.clone(),
                    slhdsa_sha2_256f_sig_hex: signed.slhdsa_sha2_256f_sig_hex.clone(),
                },
            )
            .is_err(),
            "summary signature must NOT verify against raw JSON payload"
        );

        // 3. Wrong pinned verifier pubkey MUST fail.
        assert!(signed.verify(Some(&vk2)).is_err());

        // 4. Tampered payload field MUST fail.
        let mut tampered_field = signed.clone();
        tampered_field.payload.turns_count = 2;
        assert!(tampered_field.verify(Some(&vk1)).is_err());

        let mut tampered_tier = signed.clone();
        tampered_tier.payload.assurance_tier = AssuranceTier::ApiProvenance;
        assert!(tampered_tier.verify(Some(&vk1)).is_err());

        // 5. Tampered ML-DSA-87 or SLH-DSA signature MUST fail.
        let mut tampered_mldsa = signed.clone();
        let mut bytes = hex::decode(&tampered_mldsa.mldsa87_sig_hex).unwrap();
        bytes[0] ^= 0x01;
        tampered_mldsa.mldsa87_sig_hex = hex::encode(bytes);
        assert!(tampered_mldsa.verify(Some(&vk1)).is_err());

        let mut tampered_slh = signed.clone();
        let mut slh_bytes = hex::decode(&tampered_slh.slhdsa_sha2_256f_sig_hex).unwrap();
        slh_bytes[0] ^= 0x01;
        tampered_slh.slhdsa_sha2_256f_sig_hex = hex::encode(slh_bytes);
        assert!(tampered_slh.verify(Some(&vk1)).is_err());

        // 6. Wrong protocol (even validly re-signed!) MUST fail.
        let mut wrong_proto = payload.clone();
        wrong_proto.protocol = "noldor-cnsa2-v1".to_string();
        let signed_wrong_proto = SignedSummaryReceipt::sign(wrong_proto, &kp1).unwrap();
        assert!(signed_wrong_proto.verify(Some(&vk1)).is_err());

        // 7. Mismatched initial_prompt_text vs initial_prompt_sha384 (even validly re-signed!) MUST fail.
        let mut bad_prompt = payload.clone();
        bad_prompt.initial_prompt_text = Some("different prompt".to_string());
        let signed_bad_prompt = SignedSummaryReceipt::sign(bad_prompt, &kp1).unwrap();
        assert!(signed_bad_prompt.verify(Some(&vk1)).is_err());

        // 8. Mismatched final_output_text vs final_output_sha384 (even validly re-signed!) MUST fail.
        let mut bad_output = payload.clone();
        bad_output.final_output_text = Some("different output".to_string());
        let signed_bad_output = SignedSummaryReceipt::sign(bad_output, &kp1).unwrap();
        assert!(signed_bad_output.verify(Some(&vk1)).is_err());

        // 9. Malformed transcript_merkle_root_sha384 (even validly re-signed!) MUST fail.
        let mut bad_root_hex = payload;
        bad_root_hex.transcript_merkle_root_sha384 = "not-a-valid-sha384".to_string();
        let signed_bad_root = SignedSummaryReceipt::sign(bad_root_hex, &kp1).unwrap();
        assert!(signed_bad_root.verify(Some(&vk1)).is_err());

        // 10. Zero-retention hash-only receipt (text fields omitted / None) verifies cleanly.
        let hash_only_payload = make_sample_summary(1, root, None, None);
        let signed_hash_only = SignedSummaryReceipt::sign(hash_only_payload, &kp1).unwrap();
        assert_eq!(signed_hash_only.verify(Some(&vk1)).unwrap(), verified);
    }

    #[test]
    fn test_encrypted_audit_archive_roundtrip_tamper_and_private_files() {
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.anthropic.com".to_string(),
            conn_id: 42,
            turns: vec![
                make_turn_entry(1, b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", b"{\"content\":\"hello\"}"),
                make_turn_entry(2, b"{\"messages\":[{\"role\":\"user\",\"content\":\"next\"}]}", b"{\"content\":\"done\"}"),
            ],
        };

        let key = generate_audit_key().expect("generate key");
        let wrong_key = generate_audit_key().expect("generate wrong key");
        assert_ne!(&*key, &*wrong_key);

        let ct1 = encrypt_audit_archive(&archive, &key).expect("encrypt 1");
        let ct2 = encrypt_audit_archive(&archive, &key).expect("encrypt 2");
        assert_eq!(&ct1[..8], AUDIT_ENC_MAGIC);
        assert_ne!(ct1, ct2, "fresh random AES-GCM nonces must produce distinct ciphertexts");

        let decrypted = decrypt_audit_archive(&ct1, &key).expect("decrypt valid");
        assert_eq!(decrypted, archive);

        // Wrong key MUST fail.
        assert!(decrypt_audit_archive(&ct1, &wrong_key).is_err());

        // Tampered magic MUST fail.
        let mut bad_magic = ct1.clone();
        bad_magic[0] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_magic, &key).is_err());

        // Tampered nonce MUST fail.
        let mut bad_nonce = ct1.clone();
        bad_nonce[8] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_nonce, &key).is_err());

        // Tampered ciphertext / GCM tag MUST fail.
        let mut bad_ct = ct1.clone();
        let last = bad_ct.len() - 1;
        bad_ct[last] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_ct, &key).is_err());

        // Truncated ciphertext MUST fail.
        assert!(decrypt_audit_archive(&ct1[..20], &key).is_err());

        // Disk write/read round-trip with 0o600 enforcement on Unix.
        let dir = TestTempDir::new("audit-files");
        let enc_path = dir.path().join("audit.enc");
        let key_path = dir.path().join("audit.key");

        write_encrypted_audit_files(&archive, &enc_path, &key_path)
            .expect("write encrypted audit files");

        let loaded_key = read_audit_key_file(&key_path).expect("read audit key file");
        let loaded_ct = fs::read(&enc_path).expect("read audit.enc");
        let loaded_archive = decrypt_audit_archive(&loaded_ct, &loaded_key)
            .expect("decrypt audit.enc with audit.key");
        assert_eq!(loaded_archive, archive);

        // Distinct path guard.
        assert!(write_encrypted_audit_files(&archive, &enc_path, &enc_path).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let enc_mode = fs::metadata(&enc_path).unwrap().permissions().mode() & 0o777;
            let key_mode = fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(enc_mode, 0o600, "audit.enc MUST be 0o600");
            assert_eq!(key_mode, 0o600, "audit.key MUST be 0o600");

            // Symlink refusal on both read and write.
            let link_path = dir.path().join("audit-key.link");
            std::os::unix::fs::symlink(&key_path, &link_path).expect("create symlink");
            assert!(read_audit_key_file(&link_path).is_err());
            assert!(write_encrypted_audit_files(&archive, &enc_path, &link_path).is_err());

            // Overly permissive key file (0o644) MUST be rejected.
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(read_audit_key_file(&key_path).is_err());
        }
    }

    #[test]
    fn reveal_checks_leaf_limits_even_for_in_memory_archives() -> Result<()> {
        let key = PqDualKeypair::generate()?;
        let export = |len| {
            let mut entry = make_turn_entry(17, b"{}", b"[]");
            entry.leaf.canonical_model = "m".repeat(len);
            let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
            let mut payload = make_sample_summary(1, root, None, None);
            payload.models_used = vec![entry.leaf.canonical_model.clone()];
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: payload.host.clone(),
                conn_id: payload.conn_id,
                turns: vec![entry],
            };
            let signed = SignedSummaryReceipt::sign(payload, &key)?;
            reveal_turns_with_json(&signed, &archive, &[])
        };

        let (bundle, bytes) = export(MAX_CANONICAL_MODEL_FIELD_LEN)?;
        assert_eq!(parse_revealed_turns_bundle_bounded(&bytes)?, bundle);
        let error = export(MAX_CANONICAL_MODEL_FIELD_LEN + 1).unwrap_err();
        assert!(error.to_string().contains("canonical_model"));
        Ok(())
    }

    #[test]
    fn test_reveal_turns_and_verify_selective_all_and_forgeries() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();
        let other_vk = PqDualKeypair::generate().unwrap().verifying_key();

        // Include a binary (non-UTF-8) turn body to verify bit-exact base64 verification & utf8=None.
        let binary_req: &[u8] = &[0x1f, 0x8b, 0x08, 0x00, 0xff, 0xfe, 0x01, 0x02];
        let turns = vec![
            make_turn_entry(1, b"{\"turn\":1,\"msg\":\"alpha\"}", b"{\"reply\":\"one\"}"),
            make_turn_entry(2, binary_req, b"{\"reply\":\"two\"}"),
            make_turn_entry(3, b"{\"turn\":3,\"msg\":\"gamma\"}", b"{\"reply\":\"three\"}"),
            make_turn_entry(4, b"{\"turn\":4,\"msg\":\"delta\"}", b"{\"reply\":\"four\"}"),
            make_turn_entry(5, b"{\"turn\":5,\"msg\":\"epsilon\"}", b"{\"reply\":\"five\"}"),
        ];
        let leaves: Vec<[u8; 48]> = turns
            .iter()
            .map(|e| compute_turn_leaf_sha384(&e.leaf))
            .collect();
        let root = compute_merkle_root_sha384(&leaves);

        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 7,
            turns,
        };
        let summary = SignedSummaryReceipt::sign(
            make_sample_summary(5, root, None, None),
            &kp,
        )
        .expect("sign summary");

        // 1. Selective reveal of turns 2 (binary) and 5 (odd promoted rightmost leaf).
        let selective = reveal_turns_from_archive(&summary, &archive, &[2, 5])
            .expect("reveal turns 2 and 5");
        assert_eq!(selective.protocol, REVEAL_BUNDLE_PROTOCOL);
        assert_eq!(selective.revealed_turns.len(), 2);
        assert_eq!(selective.revealed_turns[0].leaf.turn_index, 2);
        assert_eq!(selective.revealed_turns[0].merkle_proof.leaf_index, 1);
        assert!(selective.revealed_turns[0].request_body_utf8.is_none());
        assert_eq!(
            selective.revealed_turns[0].response_body_utf8.as_deref(),
            Some("{\"reply\":\"two\"}")
        );
        assert_eq!(selective.revealed_turns[1].leaf.turn_index, 5);
        assert_eq!(selective.revealed_turns[1].merkle_proof.leaf_index, 4);
        assert_eq!(
            verify_revealed_turns(&summary, &selective, Some(&vk)).expect("verify selective"),
            2
        );
        let reordered = reveal_turns_from_archive(&summary, &archive, &[5, 2, 5, 2]).unwrap();
        assert!(
            reordered
                .revealed_turns
                .iter()
                .eq(selective.revealed_turns.iter().rev())
        );

        // 2. Reveal ALL turns when `turn_indices` is empty.
        let all = reveal_turns_from_archive(&summary, &archive, &[]).expect("reveal all");
        assert_eq!(all.revealed_turns.len(), 5);
        assert_eq!(
            verify_revealed_turns(&summary, &all, Some(&vk)).expect("verify all"),
            5
        );

        // 3. Missing requested turn_index fails in reveal_turns_from_archive.
        assert_eq!(
            reveal_turns_from_archive(&summary, &archive, &[99])
                .unwrap_err()
                .to_string(),
            "requested turn_index 99 not found in LocalAuditArchive (available turn indices: [1, 2, 3, 4, 5])"
        );

        // 4. Tampered revealed request_body_b64 MUST be rejected.
        let mut bad_req = selective.clone();
        bad_req.revealed_turns[1].request_body_b64 = base64_encode(b"forged request");
        bad_req.revealed_turns[1].request_body_utf8 = Some("forged request".to_string());
        assert!(verify_revealed_turns(&summary, &bad_req, Some(&vk)).is_err());

        // 5. Tampered revealed response_body_b64 MUST be rejected.
        let mut bad_resp = selective.clone();
        bad_resp.revealed_turns[1].response_body_b64 = base64_encode(b"forged response");
        bad_resp.revealed_turns[1].response_body_utf8 = Some("forged response".to_string());
        assert!(verify_revealed_turns(&summary, &bad_resp, Some(&vk)).is_err());

        // 6. Spoofed request_body_utf8 / response_body_utf8 (mismatching valid b64) MUST be rejected!
        let mut spoofed_req_utf8 = selective.clone();
        spoofed_req_utf8.revealed_turns[1].request_body_utf8 = Some("spoofed preview".to_string());
        assert!(verify_revealed_turns(&summary, &spoofed_req_utf8, Some(&vk)).is_err());

        let mut spoofed_resp_utf8 = selective.clone();
        spoofed_resp_utf8.revealed_turns[0].response_body_utf8 = Some("spoofed reply".to_string());
        assert!(verify_revealed_turns(&summary, &spoofed_resp_utf8, Some(&vk)).is_err());

        // 7. Forged Merkle proof step MUST be rejected.
        let mut forged_proof = selective.clone();
        let mut sib = decode_sha384_hex(
            &forged_proof.revealed_turns[0].merkle_proof.steps[0].sibling_sha384_hex,
        )
        .unwrap();
        sib[0] ^= 0x42;
        forged_proof.revealed_turns[0].merkle_proof.steps[0].sibling_sha384_hex =
            hex::encode(sib);
        assert!(verify_revealed_turns(&summary, &forged_proof, Some(&vk)).is_err());

        // 8. Forged total_leaves (mismatching signed summary.payload.turns_count) MUST be rejected.
        let mut forged_total = selective.clone();
        forged_total.revealed_turns[0].merkle_proof.total_leaves = 6;
        assert!(verify_revealed_turns(&summary, &forged_total, Some(&vk)).is_err());

        // 9. Duplicate leaf_index in bundle MUST be rejected.
        let mut dup_leaf = selective.clone();
        let dup_turn = dup_leaf.revealed_turns[0].clone();
        dup_leaf.revealed_turns.push(dup_turn);
        assert!(verify_revealed_turns(&summary, &dup_leaf, Some(&vk)).is_err());

        // 9. Empty revealed_turns MUST be rejected.
        let mut empty_bundle = selective.clone();
        empty_bundle.revealed_turns.clear();
        assert!(verify_revealed_turns(&summary, &empty_bundle, Some(&vk)).is_err());

        // 10. Wrong bundle protocol / root / pinned verifier pubkey MUST be rejected.
        let mut wrong_proto = selective.clone();
        wrong_proto.protocol = "noldor-reveal-v2".to_string();
        assert!(verify_revealed_turns(&summary, &wrong_proto, Some(&vk)).is_err());

        let mut wrong_root = selective.clone();
        wrong_root.summary_merkle_root_sha384 = hex::encode([0xaa; 48]);
        assert!(verify_revealed_turns(&summary, &wrong_root, Some(&vk)).is_err());

        assert!(verify_revealed_turns(&summary, &selective, Some(&other_vk)).is_err());

        // 11. Tampered archive body fails inside reveal_turns_from_archive.
        let mut bad_archive = archive;
        bad_archive.turns[0].request_body_zstd_b64 =
            base64_encode(&zstd::encode_all(b"tampered".as_slice(), 3).unwrap());
        assert!(reveal_turns_from_archive(&summary, &bad_archive, &[1]).is_err());
    }

    #[test]
    fn test_verify_fails_closed_on_integrity_and_tier_invariants() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let base = make_sample_summary(1, root, None, None);

        // Baseline valid PureInference receipt passes both verify_signature_and_digests_only and verify.
        let signed_ok = SignedSummaryReceipt::sign(base.clone(), &kp).unwrap();
        assert!(signed_ok.verify_signature_and_digests_only(Some(&vk)).is_ok());
        assert!(signed_ok.verify(Some(&vk)).is_ok());

        // 1. turns_count == 0 (even validly re-signed with ApiProvenance) MUST fail verify(),
        //    while verify_signature_and_digests_only() still passes.
        let mut zero_turns = base.clone();
        zero_turns.turns_count = 0;
        zero_turns.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_zero = SignedSummaryReceipt::sign(zero_turns, &kp).unwrap();
        assert!(signed_zero.verify_signature_and_digests_only(Some(&vk)).is_ok());
        assert!(signed_zero.verify(Some(&vk)).is_err());

        // 2. anti_body_tamper_ok == false MUST fail verify().
        let mut bad_tamper = base.clone();
        bad_tamper.anti_body_tamper_ok = false;
        bad_tamper.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_bad_tamper = SignedSummaryReceipt::sign(bad_tamper, &kp).unwrap();
        assert!(signed_bad_tamper.verify(Some(&vk)).is_err());

        // 3. chain_verified == false MUST fail verify().
        let mut bad_chain = base.clone();
        bad_chain.chain_verified = false;
        bad_chain.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_bad_chain = SignedSummaryReceipt::sign(bad_chain, &kp).unwrap();
        assert!(signed_bad_chain.verify(Some(&vk)).is_err());

        // 4. Spoofed PureInference invariants (all validly re-signed) MUST fail verify():
        //    a) unknown host
        let mut unknown_host = base.clone();
        unknown_host.host = "evil.example.com".to_string();
        assert!(
            SignedSummaryReceipt::sign(unknown_host, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    b) pure_single_user_turn == false
        let mut not_single_user = base.clone();
        not_single_user.pure_single_user_turn = false;
        assert!(
            SignedSummaryReceipt::sign(not_single_user, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    c) all_turns_completed_2xx == false
        let mut non_2xx = base.clone();
        non_2xx.all_turns_completed_2xx = false;
        assert!(
            SignedSummaryReceipt::sign(non_2xx, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    d) turns_count != 1
        let mut multi_turn_pure = base.clone();
        multi_turn_pure.turns_count = 2;
        assert!(
            SignedSummaryReceipt::sign(multi_turn_pure, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    e) strict_anti_forcing_ok == false
        let mut no_anti_forcing = base.clone();
        no_anti_forcing.strict_anti_forcing_ok = false;
        assert!(
            SignedSummaryReceipt::sign(no_anti_forcing, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    f) had_session_abort_or_error == true
        let mut had_abort = base.clone();
        had_abort.had_session_abort_or_error = true;
        assert!(
            SignedSummaryReceipt::sign(had_abort, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // 5. Spoofed PinnedSandbox with non-hex / short / missing repo_commit_sha MUST fail verify().
        for bad_commit in [None, Some("fake"), Some("deadbeef"), Some("sha256:short")] {
            let mut bad_pinned = base.clone();
            bad_pinned.turns_count = 2;
            bad_pinned.pure_single_user_turn = false;
            bad_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
            bad_pinned.repo_commit_sha = bad_commit.map(str::to_owned);
            assert!(
                SignedSummaryReceipt::sign(bad_pinned, &kp)
                    .unwrap()
                    .verify(Some(&vk))
                    .is_err(),
                "PinnedSandbox with repo_commit_sha={bad_commit:?} MUST fail verify()"
            );
        }

        // Valid PinnedSandbox with 40-hex SHA-1 and OCI sha256 digest MUST pass verify().
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let valid_oci = format!("sha256:{}", "ef".repeat(32));
        for good_commit in [valid_sha1, valid_oci.as_str()] {
            let mut good_pinned = base.clone();
            good_pinned.turns_count = 2;
            good_pinned.pure_single_user_turn = false;
            good_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
            good_pinned.repo_commit_sha = Some(good_commit.to_string());
            assert!(
                SignedSummaryReceipt::sign(good_pinned, &kp)
                    .unwrap()
                    .verify(Some(&vk))
                    .is_ok()
            );
        }

        // 6. Malformed server_cert_leaf_sha384, account_nullifier_sha384, or tee_attestation
        //    MUST fail even verify_signature_and_digests_only().
        let mut bad_cert = base.clone();
        bad_cert.server_cert_leaf_sha384 = "not-sha384".to_string();
        assert!(
            SignedSummaryReceipt::sign(bad_cert, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );

        let mut bad_nullifier = base.clone();
        bad_nullifier.account_nullifier_sha384 = Some("BAD-HEX".to_string());
        assert!(
            SignedSummaryReceipt::sign(bad_nullifier, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );

        let mut bad_tee = base;
        bad_tee.tee_attestation = Some(crate::tee::TeeAttestationBundle::IntelTdx {
            quote_b64: "not-valid-base64!!!".to_string(),
            collateral_json: None,
            measurement_hex: "00".repeat(48),
            binding_sha384_hex: "11".repeat(48),
        });
        assert!(
            SignedSummaryReceipt::sign(bad_tee, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );
    }

    #[test]
    fn test_decrypt_audit_archive_rejects_oversized_ciphertext() {
        let key = generate_audit_key().expect("generate key");
        let oversized = vec![0u8; MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES + 1];
        let err = decrypt_audit_archive(&oversized, &key)
            .expect_err("ciphertext exceeding MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES MUST fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("too large") || msg.contains("maximum"),
            "unexpected error for oversized ciphertext: {msg}"
        );
    }

    #[test]
    fn test_write_encrypted_audit_files_lexical_aliases_and_no_clobber_on_symlink() {
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 11,
            turns: vec![make_turn_entry(
                1,
                b"{\"input\":\"hello\"}",
                b"{\"output\":\"world\"}",
            )],
        };

        let dir = TestTempDir::new("aliases-and-no-clobber");
        let sub_dir = dir.path().join("sub");
        fs::create_dir_all(&sub_dir).expect("create sub dir");

        // Relative lexical alias (`./a.enc` vs `a.enc`) MUST be detected and rejected.
        assert!(
            paths_refer_to_same_target(
                Path::new("./noldor-nonexistent-alias-a.enc"),
                Path::new("noldor-nonexistent-alias-a.enc"),
            )
            .unwrap()
        );
        assert!(
            write_encrypted_audit_files(
                &archive,
                Path::new("./noldor-nonexistent-alias-a.enc"),
                Path::new("noldor-nonexistent-alias-a.enc"),
            )
            .is_err()
        );

        // Temp-dir lexical aliases (`dir/./a.enc` vs `dir/a.enc`, `dir/sub/../a.enc` vs `dir/a.enc`,
        // and `dir/missing/../a.enc` vs `dir/a.enc`) MUST all be detected and rejected.
        let plain = dir.path().join("a.enc");
        let dot_alias = dir.path().join(".").join("a.enc");
        let sub_parent_alias = dir.path().join("sub").join("..").join("a.enc");
        let missing_parent_alias = dir.path().join("missing-sub").join("..").join("a.enc");
        let distinct_key = dir.path().join("a.key");

        assert!(paths_refer_to_same_target(&dot_alias, &plain).unwrap());
        assert!(paths_refer_to_same_target(&sub_parent_alias, &plain).unwrap());
        assert!(paths_refer_to_same_target(&missing_parent_alias, &plain).unwrap());
        assert!(!paths_refer_to_same_target(&plain, &distinct_key).unwrap());

        assert!(write_encrypted_audit_files(&archive, &dot_alias, &plain).is_err());
        assert!(write_encrypted_audit_files(&archive, &sub_parent_alias, &plain).is_err());
        assert!(write_encrypted_audit_files(&archive, &missing_parent_alias, &plain).is_err());

        // Pre-existing `enc_path` MUST NOT be clobbered when `key_path` is a directory or symlink.
        let sentinel = b"PRE-EXISTING-ENCRYPTED-ARCHIVE-SENTINEL";
        write_private_file_atomic(&plain, sentinel).expect("write initial sentinel");
        assert_eq!(
            read_bounded_regular_file_nofollow(&plain, sentinel.len()).unwrap(),
            sentinel
        );
        // Bounded reader MUST reject file exceeding max_bytes by even 1 byte.
        assert!(read_bounded_regular_file_nofollow(&plain, sentinel.len() - 1).is_err());
        // Bounded reader MUST reject directories.
        assert!(read_bounded_regular_file_nofollow(&sub_dir, 1024).is_err());

        // Directory as key_path MUST fail without clobbering `plain`.
        assert!(write_encrypted_audit_files(&archive, &plain, &sub_dir).is_err());
        assert_eq!(
            fs::read(&plain).unwrap(),
            sentinel,
            "existing enc_path MUST NOT be clobbered when key_path is a directory"
        );

        #[cfg(unix)]
        {
            let target_file = dir.path().join("real-target.key");
            write_private_file_atomic(&target_file, b"untouched-target").unwrap();
            let symlink_key = dir.path().join("symlink.key");
            std::os::unix::fs::symlink(&target_file, &symlink_key).expect("create symlink");

            // Symlink as key_path MUST fail without clobbering pre-existing `plain` or symlink target.
            assert!(write_encrypted_audit_files(&archive, &plain, &symlink_key).is_err());
            assert_eq!(
                fs::read(&plain).unwrap(),
                sentinel,
                "existing enc_path MUST NOT be clobbered when key_path is a symlink"
            );
            assert_eq!(
                fs::read(&target_file).unwrap(),
                b"untouched-target",
                "symlink target MUST NOT be modified"
            );
            // Bounded nofollow reader MUST reject symlinks.
            assert!(read_bounded_regular_file_nofollow(&symlink_key, 1024).is_err());
        }

        // Verify no stray `.tmp-` staging files were left behind on error.
        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp-"),
                "stray temporary file left behind after failed audit write: {name}"
            );
        }
    }

    #[test]
    fn test_reveal_turns_from_archive_rejects_mismatched_conn_id_or_host() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"prompt\":\"alpha\"}", b"{\"reply\":\"beta\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let summary =
            SignedSummaryReceipt::sign(make_sample_summary(1, root, None, None), &kp).unwrap();

        let base_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: summary.payload.conn_id,
            turns: vec![entry],
        };

        // Matching conn_id & host (case-insensitive) succeeds.
        let mut upper_host_archive = base_archive.clone();
        upper_host_archive.host = "API.OPENAI.COM".to_string();
        let revealed = reveal_turns_from_archive(&summary, &upper_host_archive, &[1])
            .expect("case-insensitive host match should succeed");
        assert_eq!(verify_revealed_turns(&summary, &revealed, Some(&vk)).unwrap(), 1);

        // Mismatched conn_id MUST fail.
        let mut bad_conn = base_archive.clone();
        bad_conn.conn_id = summary.payload.conn_id + 1;
        let err = reveal_turns_from_archive(&summary, &bad_conn, &[1])
            .expect_err("mismatched archive.conn_id MUST fail");
        assert!(format!("{err:#}").contains("conn_id"));

        // Mismatched host MUST fail.
        let mut bad_host = base_archive;
        bad_host.host = "api.anthropic.com".to_string();
        let err = reveal_turns_from_archive(&summary, &bad_host, &[1])
            .expect_err("mismatched archive.host MUST fail");
        assert!(format!("{err:#}").contains("host"));

        // verify_revealed_turns MUST reject bundles with more turns than summary.payload.turns_count
        // BEFORE allocating seen_leaf_indices.
        let mut overfull = revealed;
        let dup = overfull.revealed_turns[0].clone();
        overfull.revealed_turns.push(dup);
        let err = verify_revealed_turns(&summary, &overfull, Some(&vk))
            .expect_err("overfull revealed_turns MUST fail");
        assert!(format!("{err:#}").contains("exceeding summary receipt turns_count"));
    }

    #[test]
    fn test_m5_verify_archive_merkle_root_leaf_only_and_rejections() {
        let kp = PqDualKeypair::generate().expect("generate keypair");

        let e1 = make_turn_entry(1, b"{\"msg\":\"one\"}", b"{\"out\":\"1\"}");
        let e2 = make_turn_entry(2, b"{\"msg\":\"two\"}", b"{\"out\":\"2\"}");
        let leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&e2.leaf),
        ];
        let root = compute_merkle_root_sha384(&leaves);
        let summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, root, None, None), &kp).unwrap();

        // Corrupt compressed body payloads intentionally to prove verify_archive_merkle_root
        // NEVER decompresses request or response bodies.
        let mut leaf_only_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "API.OPENAI.COM".to_string(),
            conn_id: summary.payload.conn_id,
            turns: vec![e1.clone(), e2.clone()],
        };
        let verified = verify_summary_for_reveal(&summary, None).unwrap();
        assert_eq!(verified.verify_archive(&leaf_only_archive).unwrap(), 2);
        for request in [true, false] {
            let mut altered = leaf_only_archive.clone();
            if request {
                altered.turns[1].request_body_zstd_b64 = e1.request_body_zstd_b64.clone();
            } else {
                altered.turns[1].response_body_zstd_b64 = e1.response_body_zstd_b64.clone();
            }
            verify_archive_merkle_root(&summary, &altered).unwrap();
            let error = verified.verify_archive(&altered).unwrap_err();
            assert!(error.to_string().contains("SHA-384 mismatch"));
        }
        leaf_only_archive.turns[0].request_body_zstd_b64 = "!!!not-base64-or-zstd!!!".to_string();
        leaf_only_archive.turns[1].response_body_zstd_b64 = "!!!not-base64-or-zstd!!!".to_string();

        verify_archive_merkle_root(&summary, &leaf_only_archive)
            .expect("leaf-only Merkle root check must succeed without decompressing bodies");

        // Wrong summary protocol rejected.
        let mut bad_proto = summary.clone();
        bad_proto.payload.protocol = "noldor-other-v1".to_string();
        assert!(verify_archive_merkle_root(&bad_proto, &leaf_only_archive).is_err());

        // Wrong archive version rejected.
        let mut bad_ver = leaf_only_archive.clone();
        bad_ver.version = LOCAL_AUDIT_ARCHIVE_VERSION + 1;
        assert!(verify_archive_merkle_root(&summary, &bad_ver).is_err());

        // Mismatched conn_id rejected.
        let mut bad_conn = leaf_only_archive.clone();
        bad_conn.conn_id += 1;
        assert!(verify_archive_merkle_root(&summary, &bad_conn).is_err());

        // Mismatched host rejected.
        let mut bad_host = leaf_only_archive.clone();
        bad_host.host = "api.anthropic.com".to_string();
        assert!(verify_archive_merkle_root(&summary, &bad_host).is_err());

        // Empty archive rejected.
        let mut empty_archive = leaf_only_archive.clone();
        empty_archive.turns.clear();
        assert!(verify_archive_merkle_root(&summary, &empty_archive).is_err());

        // Turn count mismatch rejected.
        let mut short_archive = leaf_only_archive.clone();
        short_archive.turns.pop();
        assert!(verify_archive_merkle_root(&summary, &short_archive).is_err());

        // Duplicate turn_index rejected (even if Merkle root matches those duplicate leaves!).
        let mut dup_e2 = e2;
        dup_e2.leaf.turn_index = e1.leaf.turn_index;
        let dup_leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&dup_e2.leaf),
        ];
        let dup_root = compute_merkle_root_sha384(&dup_leaves);
        let dup_summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, dup_root, None, None), &kp).unwrap();
        let dup_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: dup_summary.payload.conn_id,
            turns: vec![e1, dup_e2],
        };
        let err = verify_archive_merkle_root(&dup_summary, &dup_archive)
            .expect_err("duplicate turn_index MUST be rejected");
        assert!(format!("{err:#}").contains("duplicate turn_index"));

        // Tampered leaf / mismatched Merkle root rejected.
        let mut bad_leaf_archive = leaf_only_archive;
        bad_leaf_archive.turns[0].leaf.canonical_model = "tampered-model".to_string();
        assert!(verify_archive_merkle_root(&summary, &bad_leaf_archive).is_err());
    }

    #[test]
    fn test_l15_pinned_sandbox_nullifier_binding_and_case_insensitive_paths() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";

        let mut base_pinned = make_sample_summary(2, root, None, None);
        base_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
        base_pinned.repo_commit_sha = Some(valid_sha1.to_string());
        assert!(
            SignedSummaryReceipt::sign(base_pinned.clone(), &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_ok()
        );

        // PinnedSandbox MUST fail verify() if non-2xx, aborted, or anti-forcing failed.
        let mut non_2xx_pinned = base_pinned.clone();
        non_2xx_pinned.all_turns_completed_2xx = false;
        assert!(
            SignedSummaryReceipt::sign(non_2xx_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut aborted_pinned = base_pinned.clone();
        aborted_pinned.had_session_abort_or_error = true;
        assert!(
            SignedSummaryReceipt::sign(aborted_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut forced_pinned = base_pinned.clone();
        forced_pinned.strict_anti_forcing_ok = false;
        assert!(
            SignedSummaryReceipt::sign(forced_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // account_nullifier_sha384 requires BOTH task_id and nullifier_source in verify().
        let mut missing_task_id = base_pinned.clone();
        missing_task_id.task_id = None;
        assert!(
            SignedSummaryReceipt::sign(missing_task_id, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut missing_source = base_pinned.clone();
        missing_source.nullifier_source = None;
        assert!(
            SignedSummaryReceipt::sign(missing_source, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // Receipt with account_nullifier_sha384=None and task_id/nullifier_source=None passes.
        let mut no_nullifier = base_pinned;
        no_nullifier.account_nullifier_sha384 = None;
        no_nullifier.task_id = None;
        no_nullifier.nullifier_source = None;
        assert!(
            SignedSummaryReceipt::sign(no_nullifier, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_ok()
        );

        // Case-insensitive collision detection on macOS/Windows prevents audit.enc vs AUDIT.ENC clobber.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let dir = TestTempDir::new("l15-case-collision");
            let lower = dir.path().join("audit.enc");
            let upper = dir.path().join("AUDIT.ENC");
            assert!(paths_refer_to_same_target(&lower, &upper).unwrap());
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.openai.com".to_string(),
                conn_id: 7,
                turns: vec![entry],
            };
            assert!(
                write_encrypted_audit_files(&archive, &lower, &upper).is_err(),
                "audit.enc vs AUDIT.ENC must be rejected on macOS/Windows"
            );
        }
    }

    #[test]
    fn test_r2_m3_pinned_sandbox_requires_known_llm_host_and_reveal_dedup() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let e1 = make_turn_entry(1, b"{\"input\":\"a\"}", b"{\"output\":\"b\"}");
        let e2 = make_turn_entry(2, b"{\"input\":\"c\"}", b"{\"output\":\"d\"}");
        let leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&e2.leaf),
        ];
        let root = compute_merkle_root_sha384(&leaves);
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";

        // 1. Unknown host + valid commit MUST downgrade to ApiProvenance in classify_assurance_tier.
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "attacker-proxy.example.com",
                Some(valid_sha1),
            ),
            AssuranceTier::ApiProvenance
        );
        // Known LLM host + valid commit earns PinnedSandbox.
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.anthropic.com",
                Some(valid_sha1),
            ),
            AssuranceTier::PinnedSandbox
        );

        // 2. SignedSummaryReceipt::verify MUST reject PinnedSandbox claiming an unknown host!
        let mut spoofed_pinned = make_sample_summary(2, root, None, None);
        spoofed_pinned.host = "attacker-proxy.example.com".to_string();
        spoofed_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
        spoofed_pinned.repo_commit_sha = Some(valid_sha1.to_string());
        let err = SignedSummaryReceipt::sign(spoofed_pinned, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("PinnedSandbox with unknown host MUST fail verify()");
        assert!(format!("{err:#}").contains("PinnedSandbox"));

        // 3. reveal_turns_from_archive delegates to verify_archive_merkle_root and rejects
        //    duplicate turn_index even when Merkle root matches those duplicate leaves.
        let mut dup_e2 = e2;
        dup_e2.leaf.turn_index = e1.leaf.turn_index;
        let dup_leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&dup_e2.leaf),
        ];
        let dup_root = compute_merkle_root_sha384(&dup_leaves);
        let dup_summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, dup_root, None, None), &kp).unwrap();
        let dup_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: dup_summary.payload.conn_id,
            turns: vec![e1, dup_e2],
        };
        let dup_err = reveal_turns_from_archive(&dup_summary, &dup_archive, &[1])
            .expect_err("reveal_turns_from_archive MUST reject duplicate turn_index");
        assert!(format!("{dup_err:#}").contains("duplicate turn_index"));

        // 4. StagedPrivateFile::commit atomically replaces files cleanly (parent FD opened pre-rename).
        let dir = TestTempDir::new("r2-commit-preopen");
        let p = dir.path().join("private.dat");
        write_private_file_atomic(&p, b"v1").expect("write v1");
        assert_eq!(fs::read(&p).unwrap(), b"v1");
        write_private_file_atomic(&p, b"v2-atomic").expect("write v2");
        assert_eq!(fs::read(&p).unwrap(), b"v2-atomic");
    }

    #[test]
    fn test_r5_strict_body_zk_field_linear_merkle_and_revealed_bundle_cap() {
        let kp = PqDualKeypair::generate().expect("keypair");
        let vk = kp.verifying_key();

        // 1. [A2-H7 + A3-M6] `strict_body_zk_all_turns` distinguishes strict QS-1 body ZK from
        //    fast-body Z-disclosed sessions, while remaining backward-compatible with legacy JSON.
        let leaves_1 = vec![compute_turn_leaf_sha384(&make_turn_entry(1, b"p1", b"r1").leaf)];
        let root_1 = compute_merkle_root_sha384(&leaves_1);

        let mut s_strict = make_sample_summary(1, root_1, None, None);
        s_strict.strict_body_zk_all_turns = Some(true);
        let signed_strict = SignedSummaryReceipt::sign(s_strict, &kp).unwrap();
        signed_strict.verify(Some(&vk)).expect("strict summary verifies");
        let json_strict = serde_json::to_string(&signed_strict).unwrap();
        assert!(json_strict.contains("\"strict_body_zk_all_turns\":true"));

        let mut s_fast = make_sample_summary(1, root_1, None, None);
        s_fast.strict_body_zk_all_turns = Some(false);
        s_fast.anti_body_tamper_mode =
            Some(BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT.to_string());
        let signed_fast = SignedSummaryReceipt::sign(s_fast, &kp).unwrap();
        signed_fast.verify(Some(&vk)).expect("fast-body summary verifies");
        let json_fast = serde_json::to_string(&signed_fast).unwrap();
        assert!(json_fast.contains("\"strict_body_zk_all_turns\":false"));

        let mut s_legacy = make_sample_summary(1, root_1, None, None);
        s_legacy.strict_body_zk_all_turns = None;
        s_legacy.anti_body_tamper_mode = None;
        let signed_legacy = SignedSummaryReceipt::sign(s_legacy, &kp).unwrap();
        let json_legacy = serde_json::to_string(&signed_legacy).unwrap();
        assert!(
            !json_legacy.contains("strict_body_zk_all_turns"),
            "None must omit strict_body_zk_all_turns for backward compatibility"
        );
        let parsed_legacy: SignedSummaryReceipt = serde_json::from_str(&json_legacy).unwrap();
        assert_eq!(parsed_legacy.payload.strict_body_zk_all_turns, None);
        parsed_legacy.verify(Some(&vk)).expect("legacy summary verifies");

        // 2. [A3-L14] Pre-built `build_merkle_levels` + `merkle_proof_from_levels` matches
        //    `compute_merkle_proof` identically across sizes 1..=33 and scales O(n) in reveal.
        for n in 1..=33usize {
            let leaves: Vec<[u8; 48]> = (0..n)
                .map(|i| sha384_bytes(format!("r5-leaf-{n}-{i}").as_bytes()))
                .collect();
            let root = compute_merkle_root_sha384(&leaves);
            let levels = build_merkle_levels(leaves.clone());
            assert_eq!(levels.last().unwrap()[0], root);
            for (idx, leaf) in leaves.iter().enumerate() {
                let expected = compute_merkle_proof(&leaves, idx).unwrap();
                let fast = merkle_proof_from_levels(&levels, idx).unwrap();
                assert_eq!(fast, expected, "proof mismatch for n={n} idx={idx}");
                assert!(verify_merkle_proof(leaf, &fast, &root));
            }
        }

        let entries: Vec<LocalAuditTurnEntry> = (1..=32u64)
            .map(|i| {
                let p = format!("prompt-{i}-{}", "x".repeat(64));
                let r = format!("response-{i}-{}", "y".repeat(64));
                make_turn_entry(i, p.as_bytes(), r.as_bytes())
            })
            .collect();
        let leaf_hashes: Vec<[u8; 48]> = entries
            .iter()
            .map(|e| compute_turn_leaf_sha384(&e.leaf))
            .collect();
        let root_32 = compute_merkle_root_sha384(&leaf_hashes);
        let summary_32 =
            SignedSummaryReceipt::sign(make_sample_summary(32, root_32, None, None), &kp).unwrap();
        let archive_32 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: summary_32.payload.conn_id,
            turns: entries,
        };
        let all_ids: Vec<u64> = (1..=32).collect();
        let revealed_all = reveal_turns_from_archive(&summary_32, &archive_32, &all_ids)
            .expect("32-turn O(n) reveal must succeed");
        assert_eq!(revealed_all.revealed_turns.len(), 32);
        verify_revealed_turns(&summary_32, &revealed_all, Some(&vk))
            .expect("all 32 O(n) Merkle proofs must verify");

        // 3. [A3-L17] `enforce_revealed_bundle_size_limit` omits optional UTF-8 mirrors when over
        //    limit, and fails closed cleanly if still over limit after stripping UTF-8 mirrors.
        let big_prompt = "P".repeat(4096);
        let big_resp = "R".repeat(4096);
        let big_entry = make_turn_entry(1, big_prompt.as_bytes(), big_resp.as_bytes());
        let big_root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&big_entry.leaf)]);
        let big_summary =
            SignedSummaryReceipt::sign(make_sample_summary(1, big_root, None, None), &kp).unwrap();
        let big_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: big_summary.payload.conn_id,
            turns: vec![big_entry],
        };
        let mut bundle = reveal_turns_from_archive(&big_summary, &big_archive, &[1]).unwrap();
        assert!(bundle.revealed_turns[0].request_body_utf8.is_some());
        assert!(bundle.revealed_turns[0].response_body_utf8.is_some());

        let with_utf8_len = serde_json::to_vec_pretty(&bundle).unwrap().len();
        let mut stripped_probe = bundle.clone();
        stripped_probe.revealed_turns[0].request_body_utf8 = None;
        stripped_probe.revealed_turns[0].response_body_utf8 = None;
        let without_utf8_len = serde_json::to_vec_pretty(&stripped_probe).unwrap().len();
        assert!(
            without_utf8_len + 2000 < with_utf8_len,
            "stripping repetitive UTF-8 mirrors must substantially shrink serialized bundle"
        );

        // Cap strictly between `without_utf8_len` and `with_utf8_len`: strips UTF-8 mirrors & succeeds!
        let mid_cap = without_utf8_len + 128;
        let exported = enforce_revealed_bundle_size_limit(&mut bundle, mid_cap)
            .expect("stripping UTF-8 mirrors must bring bundle under mid_cap");
        assert!(bundle.revealed_turns[0].request_body_utf8.is_none());
        assert!(bundle.revealed_turns[0].response_body_utf8.is_none());
        assert_eq!(&*exported, &serde_json::to_vec_pretty(&bundle).unwrap());
        assert!(exported.len() <= mid_cap);
        let verified = verify_summary_for_reveal(&big_summary, Some(&vk)).unwrap();
        assert_eq!(verified.verify_turns(&bundle).unwrap(), 1);
        bundle.summary_merkle_root_sha384.push('0');
        assert!(verified.verify_turns(&bundle).is_err());
        bundle.summary_merkle_root_sha384.pop();
        verify_revealed_turns(&big_summary, &bundle, Some(&vk))
            .expect("bundle with UTF-8 mirrors stripped must still verify cleanly");

        // Cap strictly below `without_utf8_len`: fails closed cleanly!
        let err_too_big = enforce_revealed_bundle_size_limit(&mut bundle, without_utf8_len - 1)
            .expect_err("bundle exceeding cap even without UTF-8 mirrors MUST fail closed");
        assert!(
            format!("{err_too_big:#}").contains("exceeds maximum allowed"),
            "unexpected cap error: {err_too_big:#}"
        );
    }

    #[test]
    fn test_r6_close_audit_ack_mac_domain_separation_and_constant_time_verify() {
        let z1 = [0x11u8; 32];
        let z2 = [0x22u8; 32];

        let mac = compute_close_audit_ack_mac(&z1, 42, 3, 17);
        assert!(verify_close_audit_ack_mac(&z1, 42, 3, 17, &mac));

        // Every bound parameter MUST alter the MAC.
        assert!(!verify_close_audit_ack_mac(&z2, 42, 3, 17, &mac));
        assert!(!verify_close_audit_ack_mac(&z1, 43, 3, 17, &mac));
        assert!(!verify_close_audit_ack_mac(&z1, 42, 4, 17, &mac));
        assert!(!verify_close_audit_ack_mac(&z1, 42, 3, 18, &mac));

        let mut flipped = mac;
        flipped[47] ^= 0x01;
        assert!(!verify_close_audit_ack_mac(&z1, 42, 3, 17, &flipped));

        // Verify exact preimage layout matches specification bit-for-bit.
        let mut expected_hasher = Sha384::new();
        expected_hasher.update(b"noldor-v1-close-audit-ack\0");
        expected_hasher.update(z1);
        expected_hasher.update(42u64.to_be_bytes());
        expected_hasher.update(3u32.to_be_bytes());
        expected_hasher.update(17u32.to_be_bytes());
        let expected_digest = expected_hasher.finalize();
        let mut expected = [0u8; 48];
        expected.copy_from_slice(&expected_digest);
        assert_eq!(mac, expected);
    }

    #[test]
    fn test_r6_h4_persist_summary_and_audit_bundle_atomic_generation_rollback() {
        let dir = TestTempDir::new("r6-h4-atomic-gen");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        // 1. Fresh generation commit succeeds with 0o600 permissions and zero stray artifacts.
        let v1_summary = b"{\"gen\":1,\"summary\":\"old\"}\n";
        let v1_enc = b"NLDRAUD1-v1-ciphertext-bytes";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_summary,
            v1_enc,
            v1_key,
        )
        .expect("initial atomic 3-file generation commit must succeed");
        assert_eq!(fs::read(&summary_path).unwrap(), v1_summary);
        assert_eq!(fs::read(&enc_path).unwrap(), v1_enc);
        assert_eq!(fs::read(&key_path).unwrap(), v1_key);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for p in [&summary_path, &enc_path, &key_path] {
                assert_eq!(fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600);
            }
        }

        // 2. Fault-injected failures mid-replacement (before key rename, before summary rename,
        //    AND post-rename directory fsync) MUST restore the ENTIRE v1 generation intact!
        let v2_summary = b"{\"gen\":2,\"summary\":\"new\"}\n";
        let v2_enc = b"NLDRAUD1-v2-ciphertext-bytes";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        for fault in [
            GenerationFault::FailBeforeRenameIndex(1), // fails after enc rename, before key rename
            GenerationFault::FailBeforeRenameIndex(2), // fails after enc + key rename, before summary
            GenerationFault::FailPostRenameDirSync,    // fails after all 3 renames during dir fsync
        ] {
            let err = commit_generation_files_atomic(
                dir.path(),
                &[
                    (&enc_path, v2_enc, "encrypted audit archive"),
                    (&key_path, v2_key, "audit archive key"),
                    (&summary_path, v2_summary, "summary receipt"),
                ],
                fault,
            )
            .expect_err("fault-injected generation commit MUST return Err");
            assert!(
                format!("{err:#}").contains("injected"),
                "unexpected fault error: {err:#}"
            );
            // Entire previous generation (v1) MUST be restored bit-for-bit!
            assert_eq!(
                fs::read(&enc_path).unwrap(),
                v1_enc,
                "v1 enc_path MUST be restored after {fault:?}"
            );
            assert_eq!(
                fs::read(&key_path).unwrap(),
                v1_key,
                "v1 key_path MUST be restored after {fault:?}"
            );
            assert_eq!(
                fs::read(&summary_path).unwrap(),
                v1_summary,
                "v1 summary_path MUST be restored after {fault:?}"
            );
        }

        // 3. Clean overwrite to v2 succeeds and leaves zero `.tmp-` or `.conn-backup-` artifacts.
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v2_summary,
            v2_enc,
            v2_key,
        )
        .expect("v2 atomic generation replacement must succeed");
        assert_eq!(fs::read(&summary_path).unwrap(), v2_summary);
        assert_eq!(fs::read(&enc_path).unwrap(), v2_enc);
        assert_eq!(fs::read(&key_path).unwrap(), v2_key);

        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp-") && !name.contains(".conn-backup-"),
                "stray temp/backup artifact left behind: {name}"
            );
        }

        // 4. First-time partial failure (no pre-existing files) removes newly renamed files cleanly.
        let fresh_dir = TestTempDir::new("r6-h4-fresh-rollback");
        let f_sum = fresh_dir.path().join("s.json");
        let f_enc = fresh_dir.path().join("a.enc");
        let f_key = fresh_dir.path().join("a.key");
        assert!(
            commit_generation_files_atomic(
                fresh_dir.path(),
                &[
                    (&f_enc, v2_enc, "encrypted audit archive"),
                    (&f_key, v2_key, "audit archive key"),
                    (&f_sum, v2_summary, "summary receipt"),
                ],
                GenerationFault::FailBeforeRenameIndex(2),
            )
            .is_err()
        );
        assert!(!f_enc.exists(), "newly renamed enc_path must be cleaned up on rollback");
        assert!(!f_key.exists(), "newly renamed key_path must be cleaned up on rollback");
        assert!(!f_sum.exists(), "un-renamed summary_path must not exist");
    }

    #[test]
    fn test_r6_m9_bounded_deserialization_zstd_header_and_body_budget() {
        // 1. MerkleProof with > MAX_MERKLE_PROOF_STEPS (33) MUST fail DURING serde deserialization.
        let bad_steps: Vec<serde_json::Value> = (0..=MAX_MERKLE_PROOF_STEPS)
            .map(|_| {
                serde_json::json!({
                    "sibling_sha384_hex": "00".repeat(48),
                    "sibling_is_left": false
                })
            })
            .collect();
        let bad_proof_json = serde_json::json!({
            "leaf_index": 0,
            "total_leaves": 1,
            "steps": bad_steps
        });
        let err_steps = serde_json::from_value::<MerkleProof>(bad_proof_json)
            .expect_err("MerkleProof with 33 steps MUST fail bounded deserialization");
        assert!(err_steps.to_string().contains("MerkleProof steps length"));

        // 2. Oversized string fields MUST fail DURING deserialization.
        let bad_proto_bundle = serde_json::json!({
            "protocol": "x".repeat(MAX_PROTOCOL_FIELD_LEN + 1),
            "summary_merkle_root_sha384": "00".repeat(48),
            "revealed_turns": []
        });
        assert!(
            serde_json::from_value::<RevealedTurnsBundle>(bad_proto_bundle).is_err(),
            "oversized protocol string MUST fail bounded deserialization"
        );
        let bad_root_bundle = serde_json::json!({
            "protocol": REVEAL_BUNDLE_PROTOCOL,
            "summary_merkle_root_sha384": "0".repeat(MAX_HEX_DIGEST_FIELD_LEN + 1),
            "revealed_turns": []
        });
        assert!(
            serde_json::from_value::<RevealedTurnsBundle>(bad_root_bundle).is_err(),
            "oversized summary_merkle_root_sha384 string MUST fail bounded deserialization"
        );

        // 3. RevealedTurnsBundle with > MAX_SUMMARY_TURNS entries MUST fail DURING deserialization.
        let tiny_turn = serde_json::json!({
            "leaf": {
                "turn_index": 1,
                "request_line": "POST /v1 HTTP/1.1",
                "request_body_sha384": "00".repeat(48),
                "response_body_sha384": "00".repeat(48),
                "canonical_model": "m",
                "reasoning_effort": "low",
                "tool_calls_digest_sha384": empty_tool_calls_digest_sha384_hex()
            },
            "merkle_proof": {
                "leaf_index": 0,
                "total_leaves": 1,
                "steps": []
            },
            "request_body_b64": "",
            "response_body_b64": ""
        });
        let tiny_turn_str = serde_json::to_string(&tiny_turn).unwrap();
        let mut huge_turns_json = String::with_capacity(
            (tiny_turn_str.len() + 1) * (MAX_SUMMARY_TURNS + 2) + 256,
        );
        huge_turns_json.push_str("{\"protocol\":\"noldor-reveal-v1\",\"summary_merkle_root_sha384\":\"");
        huge_turns_json.push_str(&"00".repeat(48));
        huge_turns_json.push_str("\",\"revealed_turns\":[");
        for i in 0..=MAX_SUMMARY_TURNS {
            if i > 0 {
                huge_turns_json.push(',');
            }
            huge_turns_json.push_str(&tiny_turn_str);
        }
        huge_turns_json.push_str("]}");
        let err_turns = serde_json::from_str::<RevealedTurnsBundle>(&huge_turns_json)
            .expect_err("RevealedTurnsBundle exceeding MAX_SUMMARY_TURNS MUST fail during deserialization");
        assert!(err_turns.to_string().contains("MAX_SUMMARY_TURNS") || err_turns.to_string().contains("exceeds maximum allowed"));

        // 4. `base64_decoded_len_no_alloc` exact length checks without heap allocation.
        assert_eq!(base64_decoded_len_no_alloc("").unwrap(), 0);
        assert_eq!(base64_decoded_len_no_alloc("YQ==").unwrap(), 1);
        assert_eq!(base64_decoded_len_no_alloc("YWI=").unwrap(), 2);
        assert_eq!(base64_decoded_len_no_alloc("YWJj").unwrap(), 3);
        assert!(base64_decoded_len_no_alloc("abc").is_err());

        // 5. RFC 8878 `zstd_declared_frame_content_size` parses all 4 FCS flag modes accurately,
        //    and `reveal_turns_from_archive` rejects a tiny forged zstd header declaring > 64 MiB
        //    BEFORE allocating/decompressing!
        // Mode (0, single_segment=1): 1-byte FCS = 42
        assert_eq!(
            zstd_declared_frame_content_size(&[0x28, 0xB5, 0x2F, 0xFD, 0x20, 42]),
            Some(42)
        );
        // Mode (1, single_segment=1): 2-byte FCS = 100 + 256 = 356
        assert_eq!(
            zstd_declared_frame_content_size(&[0x28, 0xB5, 0x2F, 0xFD, 0x60, 100, 0]),
            Some(356)
        );
        // Mode (2, single_segment=1): 4-byte FCS = 100 MiB
        let fcs_100m = (100u32 << 20).to_le_bytes();
        let forged_100m_hdr = [
            0x28,
            0xB5,
            0x2F,
            0xFD,
            0xA0, // fcs_flag=2, single_segment=1, dict=0
            fcs_100m[0],
            fcs_100m[1],
            fcs_100m[2],
            fcs_100m[3],
        ];
        assert_eq!(
            zstd_declared_frame_content_size(&forged_100m_hdr),
            Some(100 << 20)
        );
        // Mode (3, single_segment=1): 8-byte FCS
        let fcs_8b = (200u64 << 20).to_le_bytes();
        let mut hdr_8b = vec![0x28, 0xB5, 0x2F, 0xFD, 0xE0];
        hdr_8b.extend_from_slice(&fcs_8b);
        assert_eq!(zstd_declared_frame_content_size(&hdr_8b), Some(200 << 20));
        // Streaming mode (fcs_flag=0, single_segment=0): None
        assert_eq!(
            zstd_declared_frame_content_size(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00]),
            None
        );

        let kp = PqDualKeypair::generate().unwrap();
        let mut forged_entry = make_turn_entry(1, b"req", b"resp");
        forged_entry.request_body_zstd_b64 = base64_encode(&forged_100m_hdr);
        let forged_root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&forged_entry.leaf)]);
        let forged_sum =
            SignedSummaryReceipt::sign(make_sample_summary(1, forged_root, None, None), &kp)
                .unwrap();
        let forged_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: forged_sum.payload.conn_id,
            turns: vec![forged_entry],
        };
        let err_zstd_hdr = reveal_turns_from_archive(&forged_sum, &forged_archive, &[1])
            .expect_err("zstd frame header declaring 100 MiB MUST fail before decompression");
        assert!(
            format!("{err_zstd_hdr:#}").contains("declares")
                && format!("{err_zstd_hdr:#}").contains("remaining budget"),
            "unexpected zstd header error: {err_zstd_hdr:#}"
        );
    }

    #[test]
    fn test_r6_m10_pure_inference_tools_consistency_and_l6_task_nullifier_invariants() {
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();

        let clean_entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let clean_root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&clean_entry.leaf)]);
        let base_pure = make_sample_summary(1, clean_root, None, None);
        assert_eq!(base_pure.assurance_tier, AssuranceTier::PureInference);

        // 1. [R6-N-M10] PureInference with `tools_seen == Some(true)` MUST fail verify().
        let mut pure_with_tools_flag = base_pure.clone();
        pure_with_tools_flag.tools_seen = Some(true);
        let err_tools = SignedSummaryReceipt::sign(pure_with_tools_flag, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("PureInference with tools_seen=Some(true) MUST fail verify()");
        assert!(format!("{err_tools:#}").contains("tools_seen=true"));

        // Legacy PureInference (`tools_seen == None`) still passes standalone verify()...
        let mut legacy_pure = base_pure.clone();
        legacy_pure.tools_seen = None;
        let signed_legacy_pure = SignedSummaryReceipt::sign(legacy_pure, &kp).unwrap();
        signed_legacy_pure.verify(Some(&vk)).expect("legacy PureInference passes standalone verify");

        // ...BUT if a revealed turn carries a non-empty `tool_calls_digest_sha384`,
        // `verify_revealed_turns` MUST REJECT the contradiction!
        let mut tool_turn_entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        tool_turn_entry.leaf.tool_calls_digest_sha384 =
            hex::encode(sha384_bytes(b"[{\"name\":\"bash\",\"args\":\"ls\"}]"));
        assert_ne!(
            tool_turn_entry.leaf.tool_calls_digest_sha384,
            empty_tool_calls_digest_sha384_hex()
        );
        let tool_leaf_hash = compute_turn_leaf_sha384(&tool_turn_entry.leaf);
        let tool_root = compute_merkle_root_sha384(&[tool_leaf_hash]);
        let mut contradictory_pure = make_sample_summary(1, tool_root, None, None);
        contradictory_pure.tools_seen = None; // even on legacy receipt without tools_seen!
        let signed_contradictory = SignedSummaryReceipt::sign(contradictory_pure, &kp).unwrap();
        let tool_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: signed_contradictory.payload.conn_id,
            turns: vec![tool_turn_entry],
        };
        let revealed_tool = reveal_turns_from_archive(&signed_contradictory, &tool_archive, &[1])
            .expect("reveal produces bundle with authenticated non-empty tool leaf");
        let err_reveal_tools = verify_revealed_turns(&signed_contradictory, &revealed_tool, Some(&vk))
            .expect_err("verify_revealed_turns MUST reject non-empty tool_calls_digest_sha384 under PureInference");
        assert!(format!("{err_reveal_tools:#}").contains("tool_calls_digest_sha384"));
        let private = verify_summary_for_reveal(&signed_contradictory, Some(&vk)).unwrap();
        let err = private.verify_archive(&tool_archive).unwrap_err();
        assert!(err.to_string().contains("tool_calls_digest_sha384"));

        // 2. [R6-N-L6] Orphaned `nullifier_source` (without `account_nullifier_sha384`) MUST fail!
        let mut orphaned_src = base_pure.clone();
        orphaned_src.task_id = None;
        orphaned_src.account_nullifier_sha384 = None;
        orphaned_src.nullifier_source = Some("zk-jwt-sub".to_string());
        let err_orphan = SignedSummaryReceipt::sign(orphaned_src, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("orphaned nullifier_source MUST fail verify()");
        assert!(format!("{err_orphan:#}").contains("orphaned nullifier_source"));

        // Even ApiProvenance MUST reject orphaned `nullifier_source`!
        let mut orphaned_api = base_pure.clone();
        orphaned_api.assurance_tier = AssuranceTier::ApiProvenance;
        orphaned_api.task_id = None;
        orphaned_api.account_nullifier_sha384 = None;
        orphaned_api.nullifier_source = Some("anthropic-org".to_string());
        assert!(
            SignedSummaryReceipt::sign(orphaned_api, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // 3. [R6-N-L6] Task-bound PureInference and PinnedSandbox WITHOUT `account_nullifier_sha384`
        //    MUST fail verify(), matching live HTTP/WS producer invariants!
        let mut task_no_nul_pure = base_pure.clone();
        task_no_nul_pure.task_id = Some("task-l6-pure".to_string());
        task_no_nul_pure.account_nullifier_sha384 = None;
        task_no_nul_pure.nullifier_source = None;
        let err_pure_nul = SignedSummaryReceipt::sign(task_no_nul_pure, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("task-bound PureInference without account_nullifier_sha384 MUST fail verify()");
        assert!(format!("{err_pure_nul:#}").contains("account_nullifier_sha384"));

        let mut task_no_nul_pinned = make_sample_summary(2, clean_root, None, None);
        task_no_nul_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
        task_no_nul_pinned.repo_commit_sha = Some("a".repeat(40));
        task_no_nul_pinned.task_id = Some("task-l6-pinned".to_string());
        task_no_nul_pinned.account_nullifier_sha384 = None;
        task_no_nul_pinned.nullifier_source = None;
        let err_pinned_nul = SignedSummaryReceipt::sign(task_no_nul_pinned, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("task-bound PinnedSandbox without account_nullifier_sha384 MUST fail verify()");
        assert!(format!("{err_pinned_nul:#}").contains("account_nullifier_sha384"));

        // Non-task-bound PureInference (task_id=None, nullifier=None, source=None) still passes!
        let mut no_task_pure = base_pure;
        no_task_pure.task_id = None;
        no_task_pure.account_nullifier_sha384 = None;
        no_task_pure.nullifier_source = None;
        SignedSummaryReceipt::sign(no_task_pure, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect("non-task-bound PureInference without nullifier must still pass");
    }

    #[test]
    fn test_r7_h1_anti_body_tamper_mode_and_l2_task_id_and_l3_max_turns() {
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();
        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let base = make_sample_summary(1, root, None, None);

        // 1. [R7-N-H1] `anti_body_tamper_mode` consistency with `strict_body_zk_all_turns`.
        let mut prev_ok = base.clone();
        prev_ok.anti_body_tamper_mode = Some(BODY_INTEGRITY_MODE_PREVENTIVE_ZK.to_string());
        prev_ok.strict_body_zk_all_turns = Some(true);
        SignedSummaryReceipt::sign(prev_ok, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect("preventive-zk with strict_body_zk_all_turns=Some(true) must pass");

        let mut prev_bad_false = base.clone();
        prev_bad_false.anti_body_tamper_mode = Some(BODY_INTEGRITY_MODE_PREVENTIVE_ZK.to_string());
        prev_bad_false.strict_body_zk_all_turns = Some(false);
        assert!(
            SignedSummaryReceipt::sign(prev_bad_false, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err(),
            "preventive-zk with strict_body_zk_all_turns=Some(false) MUST fail"
        );

        let mut prev_bad_none = base.clone();
        prev_bad_none.anti_body_tamper_mode = Some(BODY_INTEGRITY_MODE_PREVENTIVE_ZK.to_string());
        prev_bad_none.strict_body_zk_all_turns = None;
        assert!(
            SignedSummaryReceipt::sign(prev_bad_none, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err(),
            "preventive-zk with strict_body_zk_all_turns=None MUST fail"
        );

        let mut close_ok = base.clone();
        close_ok.anti_body_tamper_mode =
            Some(BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT.to_string());
        close_ok.strict_body_zk_all_turns = Some(false);
        SignedSummaryReceipt::sign(close_ok, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect("relay-attested-close-audit with strict_body_zk_all_turns=Some(false) must pass");

        let mut close_bad_true = base.clone();
        close_bad_true.anti_body_tamper_mode =
            Some(BODY_INTEGRITY_MODE_RELAY_ATTESTED_CLOSE_AUDIT.to_string());
        close_bad_true.strict_body_zk_all_turns = Some(true);
        assert!(
            SignedSummaryReceipt::sign(close_bad_true, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err(),
            "relay-attested-close-audit with strict_body_zk_all_turns=Some(true) MUST fail"
        );

        let mut unknown_mode = base.clone();
        unknown_mode.anti_body_tamper_mode = Some("unrecognized-mode".to_string());
        assert!(
            SignedSummaryReceipt::sign(unknown_mode, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err(),
            "unrecognized anti_body_tamper_mode MUST fail"
        );

        let mut legacy_none = base.clone();
        legacy_none.anti_body_tamper_mode = None;
        let signed_legacy = SignedSummaryReceipt::sign(legacy_none, &kp).unwrap();
        assert!(
            !serde_json::to_string(&signed_legacy)
                .unwrap()
                .contains("anti_body_tamper_mode"),
            "None anti_body_tamper_mode must omit field for legacy backward compatibility"
        );
        signed_legacy
            .verify(Some(&vk))
            .expect("legacy summary without anti_body_tamper_mode must verify");

        // 2. [R7-N-L2] Any present `task_id` (including whitespace-only `Some("   ")`) MUST fail
        //    strict validation across ALL tiers even when nullifier is absent!
        for bad_tid in [
            "".to_string(),
            "   ".to_string(),
            "\t\n".to_string(),
            " task-1 ".to_string(),
            "task\n1".to_string(),
            "task\0id".to_string(),
            "t".repeat(MAX_TASK_ID_BYTES + 1),
        ] {
            for tier in [
                AssuranceTier::PureInference,
                AssuranceTier::PinnedSandbox,
                AssuranceTier::ApiProvenance,
            ] {
                let mut s = base.clone();
                s.assurance_tier = tier;
                if tier == AssuranceTier::PinnedSandbox {
                    s.repo_commit_sha = Some("a".repeat(40));
                }
                s.task_id = Some(bad_tid.clone());
                s.account_nullifier_sha384 = None;
                s.nullifier_source = None;
                let err = SignedSummaryReceipt::sign(s, &kp)
                    .unwrap()
                    .verify(Some(&vk))
                    .expect_err(&format!("invalid task_id {bad_tid:?} on {tier:?} MUST fail"));
                assert!(
                    format!("{err:#}").contains("invalid task_id"),
                    "unexpected task_id error: {err:#}"
                );
            }
        }

        // 3. [R7-N-L3] `turns_count > MAX_SUMMARY_TURNS` MUST fail BOTH `verify()` AND
        //    `reveal_turns_from_archive()` immediately before building proofs/bodies!
        let mut oversized_turns = base;
        oversized_turns.assurance_tier = AssuranceTier::ApiProvenance;
        oversized_turns.turns_count = MAX_SUMMARY_TURNS + 1;
        let signed_oversized = SignedSummaryReceipt::sign(oversized_turns, &kp).unwrap();
        let err_verify = signed_oversized
            .verify(Some(&vk))
            .expect_err("turns_count > MAX_SUMMARY_TURNS MUST fail verify()");
        assert!(format!("{err_verify:#}").contains("exceeding maximum allowed"));

        let small_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: signed_oversized.payload.conn_id,
            turns: vec![entry],
        };
        let err_reveal = reveal_turns_from_archive(&signed_oversized, &small_archive, &[])
            .expect_err("reveal_turns_from_archive MUST reject turns_count > MAX_SUMMARY_TURNS early");
        assert!(format!("{err_reveal:#}").contains("exceeds maximum allowed"));
    }

    #[test]
    fn test_r7_h2_m5_atomic_generation_manifest_flock_resolver_and_rollback_sync_backup() {
        let dir = TestTempDir::new("r7-h2-m5-gen");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        // 1. No manifest yet -> `resolve_generation_bundle_paths` falls back to direct paths.
        let (r_sum, r_enc, r_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        assert_eq!((r_sum, r_enc, r_key), (summary_path.clone(), enc_path.clone(), key_path.clone()));

        // 2. Publish v1 via `persist_summary_and_audit_bundle_atomic`.
        let v1_summary = b"{\"gen\":1,\"summary\":\"v1\"}\n";
        let v1_enc = b"NLDRAUD1-r7-v1-ciphertext";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_summary,
            v1_enc,
            v1_key,
        )
        .expect("v1 atomic generation publication must succeed");

        let manifest_path = dir.path().join(".conn-001.gen.json");
        assert!(manifest_path.is_file(), "atomic generation manifest must exist");

        let (g1_sum, g1_enc, g1_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        assert_ne!(g1_sum, summary_path, "must resolve into immutable generation dir");
        assert_eq!(fs::read(&g1_sum).unwrap(), v1_summary);
        assert_eq!(fs::read(&g1_enc).unwrap(), v1_enc);
        assert_eq!(fs::read(&g1_key).unwrap(), v1_key);

        // 3. Simulated mid-rename crash on top-level compatibility files (`enc_path` mutated to v2
        //    while `summary_path` & `key_path` still hold v1): resolver STILL returns pure v1!
        fs::write(&enc_path, b"NLDRAUD1-mixed-partial-v2").unwrap();
        let (crash_sum, crash_enc, crash_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        assert_eq!(fs::read(&crash_sum).unwrap(), v1_summary);
        assert_eq!(fs::read(&crash_enc).unwrap(), v1_enc);
        assert_eq!(fs::read(&crash_key).unwrap(), v1_key);

        // Explicit override path (`wrong.audit.key`) MUST fall back to explicit paths!
        let alt_key = dir.path().join("wrong.audit.key");
        fs::write(&alt_key, b"9999999999999999999999999999999999999999999999999999999999999999\n")
            .unwrap();
        let (alt_r_sum, alt_r_enc, alt_r_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &alt_key).unwrap();
        assert_eq!((alt_r_sum, alt_r_enc, alt_r_key), (summary_path.clone(), enc_path.clone(), alt_key));

        // 4. Tampering with a file inside the immutable generation dir MUST fail closed on SHA-384!
        fs::write(&g1_enc, b"TAMPERED-IN-GEN-DIR").unwrap();
        let err_tamper = resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path)
            .expect_err("tampered immutable generation file MUST fail SHA-384 verification");
        assert!(format!("{err_tamper:#}").contains("SHA-384 mismatch"));

        // 5. Publish v2 cleanly -> replaces manifest, removes old v1 generation dir, resolves to v2!
        let v2_summary = b"{\"gen\":2,\"summary\":\"v2\"}\n";
        let v2_enc = b"NLDRAUD1-r7-v2-ciphertext";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v2_summary,
            v2_enc,
            v2_key,
        )
        .expect("v2 atomic generation publication must succeed");
        assert!(!g1_sum.parent().unwrap().exists(), "superseded v1 gen dir must be cleaned up");
        let (g2_sum, g2_enc, g2_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        assert_eq!(fs::read(&g2_sum).unwrap(), v2_summary);
        assert_eq!(fs::read(&g2_enc).unwrap(), v2_enc);
        assert_eq!(fs::read(&g2_key).unwrap(), v2_key);

        // 6. [R7-N-M5] Rollback `fsync` failure MUST preserve backup directory and return its path!
        let err_rb = commit_generation_files_atomic(
            dir.path(),
            &[
                (&enc_path, b"NLDRAUD1-v3-fail", "encrypted audit archive"),
                (&key_path, b"3333333333333333333333333333333333333333333333333333333333333333\n", "audit archive key"),
                (&summary_path, b"{\"gen\":3}\n", "summary receipt"),
            ],
            GenerationFault::FailBeforeRenameIndexAndRollbackSync(1),
        )
        .expect_err("rollback directory fsync failure MUST return Err");
        let err_rb_msg = format!("{err_rb:#}");
        assert!(
            err_rb_msg.contains("intact previous generation preserved in")
                && err_rb_msg.contains(".conn-backup-"),
            "error must report preserved backup dir path: {err_rb_msg}"
        );
        let preserved_backups: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".conn-backup-"))
            })
            .collect();
        assert_eq!(
            preserved_backups.len(),
            1,
            "backup directory MUST remain intact on disk when rollback fsync fails"
        );
        let _ = fs::remove_dir_all(&preserved_backups[0]);

        // [R7-N-M5] `open_dir_for_sync` MUST fail closed on missing or unreadable directory!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert!(open_dir_for_sync(&dir.path().join("nonexistent-dir"), "test").is_err());
            let no_read_dir = dir.path().join("no-read-dir");
            fs::create_dir(&no_read_dir).unwrap();
            fs::set_permissions(&no_read_dir, fs::Permissions::from_mode(0o000)).unwrap();
            // Skip permission-denied assertion only if running as root (uid 0 bypasses DAC).
            if unsafe { libc::geteuid() } != 0 {
                assert!(
                    open_dir_for_sync(&no_read_dir, "test").is_err(),
                    "open_dir_for_sync MUST NOT convert PermissionDenied into Ok(None)"
                );
            }
            let _ = fs::set_permissions(&no_read_dir, fs::Permissions::from_mode(0o700));
        }

        // 7. Concurrent multi-threaded writers serialized by `flock` MUST NEVER produce a mixed gen!
        let conc_dir = TestTempDir::new("r7-h2-concurrent");
        let c_sum = conc_dir.path().join("conn-009.summary.receipt.json");
        let c_enc = conc_dir.path().join("conn-009.audit.enc");
        let c_key = conc_dir.path().join("conn-009.audit.key");
        persist_summary_and_audit_bundle_atomic(
            conc_dir.path(),
            &c_sum,
            &c_enc,
            &c_key,
            b"GEN:0",
            b"GEN:0",
            b"0000000000000000000000000000000000000000000000000000000000000000\n",
        )
        .unwrap();

        let handles: Vec<_> = (1u32..=4)
            .map(|tid| {
                let d = conc_dir.path().to_path_buf();
                let s = c_sum.clone();
                let e = c_enc.clone();
                let k = c_key.clone();
                std::thread::spawn(move || {
                    for iter in 0..4u32 {
                        let tag = tid * 10 + iter;
                        let body = format!("GEN:{tag}");
                        let key_hex = format!("{:064x}\n", tag);
                        persist_summary_and_audit_bundle_atomic(
                            &d,
                            &s,
                            &e,
                            &k,
                            body.as_bytes(),
                            body.as_bytes(),
                            key_hex.as_bytes(),
                        )
                        .expect("concurrent serialized generation publish must succeed");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("writer thread panicked");
        }
        let (final_s, final_e, final_k) =
            resolve_generation_bundle_paths(&c_sum, &c_enc, &c_key).unwrap();
        let s_str = fs::read_to_string(&final_s).unwrap();
        let e_str = fs::read_to_string(&final_e).unwrap();
        let k_str = fs::read_to_string(&final_k).unwrap();
        assert_eq!(s_str, e_str, "resolved summary and enc must match exact same generation");
        let tag: u32 = s_str.strip_prefix("GEN:").unwrap().parse().unwrap();
        assert_eq!(k_str, format!("{:064x}\n", tag));
    }

    #[test]
    fn test_r7_m7_m8_m9_bounded_bundle_parser_16k_request_line_and_capped_archive_writer() {
        // 1. [R7-N-M8] Shared 16 KiB `MAX_LEAF_REQUEST_LINE_BYTES` round-trips cleanly & rejects >16 KiB.
        assert_eq!(MAX_LEAF_REQUEST_LINE_BYTES, 16_384);
        let key = generate_audit_key().unwrap();
        let mut entry_12k = make_turn_entry(1, b"req", b"resp");
        entry_12k.leaf.request_line = format!("POST /{} HTTP/1.1", "a".repeat(12_000));
        assert!(entry_12k.leaf.request_line.len() > 8_192);
        assert!(entry_12k.leaf.request_line.len() <= MAX_LEAF_REQUEST_LINE_BYTES);
        let arch_12k = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![entry_12k.clone()],
        };
        let ct = encrypt_audit_archive(&arch_12k, &key)
            .expect("12 KiB request line MUST encrypt cleanly under 16 KiB bound");
        let dec = decrypt_audit_archive(&ct, &key)
            .expect("12 KiB request line MUST decrypt cleanly under 16 KiB bound");
        assert_eq!(dec.turns[0].leaf.request_line, entry_12k.leaf.request_line);

        let mut entry_over_16k = make_turn_entry(1, b"req", b"resp");
        entry_over_16k.leaf.request_line = "x".repeat(MAX_LEAF_REQUEST_LINE_BYTES + 1);
        let arch_over_16k = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![entry_over_16k.clone()],
        };
        assert!(
            encrypt_audit_archive(&arch_over_16k, &key).is_err(),
            "request line > MAX_LEAF_REQUEST_LINE_BYTES MUST be rejected on encrypt"
        );
        let over_leaf_json = serde_json::to_vec(&entry_over_16k.leaf).unwrap();
        assert!(
            serde_json::from_slice::<TurnLeafRecord>(&over_leaf_json).is_err(),
            "request line > MAX_LEAF_REQUEST_LINE_BYTES MUST be rejected on deserialize"
        );

        // 2. [R7-N-M9] Streaming `CappedVecWriter` aborts immediately on exceeding cap.
        assert_eq!(MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES, 128 << 20);
        let big_body = vec![b'Z'; 4096];
        let small_arch = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 2,
            turns: vec![make_turn_entry(1, &big_body, &big_body)],
        };
        let full_json = serialize_archive_json_capped(&small_arch, 65_536)
            .expect("archive under cap must serialize cleanly");
        assert!(full_json.len() > 256);
        let err_cap = serialize_archive_json_capped(&small_arch, full_json.len() - 1)
            .expect_err("CappedVecWriter MUST abort immediately when exceeding max_bytes");
        assert!(format!("{err_cap:#}").contains("exceeds maximum allowed"));

        // 3. [R7-N-M7] `parse_revealed_turns_bundle_bounded` & strict base64 whitespace rejection.
        let kp = PqDualKeypair::generate().unwrap();
        let e1 = make_turn_entry(1, b"hello", b"world");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&e1.leaf)]);
        let sum = SignedSummaryReceipt::sign(make_sample_summary(1, root, None, None), &kp).unwrap();
        let arch = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: sum.payload.conn_id,
            turns: vec![e1],
        };
        let bundle = reveal_turns_from_archive(&sum, &arch, &[1]).unwrap();
        let valid_bytes = serde_json::to_vec_pretty(&bundle).unwrap();
        let parsed = parse_revealed_turns_bundle_bounded(&valid_bytes)
            .expect("valid RevealedTurnsBundle must parse via bounded parser");
        assert_eq!(parsed, bundle);

        // Strict ASCII whitespace rejection in base64 fields (raw, escaped `\n`, escaped `\u0020`,
        // AND escaped key `"\u0072equest_body_b64"`).
        assert!(base64_decoded_len_no_alloc("YQ== ").is_err());
        assert!(base64_decoded_len_no_alloc("YQ==\n").is_err());

        for (desc, bad_b64_raw) in [
            ("space in base64", "\"YQ== \""),
            ("newline escape in base64", "\"YQ==\\n\""),
            ("unicode space escape in base64", "\"YQ==\\u0020\""),
        ] {
            let mut bad_json = serde_json::to_string(&bundle).unwrap();
            let orig_field = format!("\"request_body_b64\":\"{}\"", bundle.revealed_turns[0].request_body_b64);
            let repl_field = format!("\"request_body_b64\":{bad_b64_raw}");
            assert!(bad_json.contains(&orig_field));
            bad_json = bad_json.replacen(&orig_field, &repl_field, 1);
            assert!(
                parse_revealed_turns_bundle_bounded(bad_json.as_bytes()).is_err(),
                "bounded parser MUST reject {desc}"
            );
            assert!(
                serde_json::from_str::<RevealedTurnsBundle>(&bad_json).is_err(),
                "serde Deserialize MUST reject {desc}"
            );
        }

        // Escaped key disguise (`\u0072equest_body_b64`) with whitespace MUST be caught by raw scanner!
        let mut disguised_json = serde_json::to_string(&bundle).unwrap();
        let orig_field = format!("\"request_body_b64\":\"{}\"", bundle.revealed_turns[0].request_body_b64);
        disguised_json = disguised_json.replacen(&orig_field, "\"\\u0072equest_body_b64\":\"   \"", 1);
        assert!(
            parse_revealed_turns_bundle_bounded(disguised_json.as_bytes()).is_err(),
            "raw pre-scanner MUST catch unicode-escaped key hiding whitespace base64"
        );

        // Oversized escaped protocol string MUST be rejected before serde scratch allocation!
        let escaped_proto = format!(
            "{{\"protocol\":\"{}\",\"summary_merkle_root_sha384\":\"{}\",\"revealed_turns\":[]}}",
            "\\u0041".repeat(MAX_PROTOCOL_FIELD_LEN + 1),
            "00".repeat(48)
        );
        assert!(
            parse_revealed_turns_bundle_bounded(escaped_proto.as_bytes()).is_err(),
            "oversized escaped protocol string MUST be rejected by raw pre-scanner"
        );
    }

    #[test]
    fn test_r8_m2_manifest_post_rename_sync_retains_both_generations() {
        let dir = TestTempDir::new("r8-m2-manifest-sync");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        let v1_sum = b"{\"gen\":1,\"summary\":\"v1\"}\n";
        let v1_enc = b"NLDRAUD1-r8-m2-v1";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_sum,
            v1_enc,
            v1_key,
        )
        .expect("v1 publish must succeed");
        let (g1_sum, _, _) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        let g1_dir = g1_sum.parent().unwrap().to_path_buf();
        assert!(g1_dir.is_dir());

        // 1. Pre-rename manifest failure MUST clean up the unpublished v2 generation directory
        //    and leave the manifest pointing intact to v1!
        let v2_sum = b"{\"gen\":2,\"summary\":\"v2\"}\n";
        let v2_enc = b"NLDRAUD1-r8-m2-v2";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        let err_pre = persist_summary_and_audit_bundle_atomic_inner(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v2_sum,
            v2_enc,
            v2_key,
            GenerationFault::FailManifestPreRename,
        )
        .expect_err("pre-rename manifest failure must return Err");
        assert!(format!("{err_pre:#}").contains("pre-rename"));
        let gen_dirs_after_pre: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| is_valid_gen_dir_name(n, "conn-001"))
            })
            .collect();
        assert_eq!(
            gen_dirs_after_pre,
            vec![g1_dir.clone()],
            "pre-rename failure must remove unpublished generation dir and retain v1"
        );
        let b1 = read_verified_generation_bundle(&summary_path, &enc_path, &key_path).unwrap();
        assert_eq!(b1.summary_bytes, v1_sum);

        // 2. Post-rename parent fsync failure (indeterminate durability): the manifest rename
        //    ALREADY occurred, so BOTH v1 and v2 generation dirs MUST be retained and readers
        //    MUST resolve & read v2 cleanly (manifest NEVER points at missing files)!
        let err_post = persist_summary_and_audit_bundle_atomic_inner(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v2_sum,
            v2_enc,
            v2_key,
            GenerationFault::FailManifestPostRenameSync,
        )
        .expect_err("post-rename manifest parent fsync failure must return Err");
        let err_post_msg = format!("{err_post:#}");
        assert!(
            err_post_msg.contains("retaining both generations"),
            "unexpected post-rename sync error: {err_post_msg}"
        );
        let gen_dirs_after_post: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| is_valid_gen_dir_name(n, "conn-001"))
            })
            .collect();
        assert_eq!(
            gen_dirs_after_post.len(),
            2,
            "post-rename manifest sync failure MUST retain BOTH v1 and v2 generation directories"
        );
        assert!(g1_dir.is_dir(), "previous generation v1 must still exist");
        let b2 = read_verified_generation_bundle(&summary_path, &enc_path, &key_path)
            .expect("reader MUST resolve & verify v2 even after post-rename parent sync error");
        assert_eq!(b2.summary_bytes, v2_sum);
        assert_eq!(b2.enc_bytes, v2_enc);
        assert_eq!(b2.key_bytes.as_slice(), v2_key);
    }

    #[test]
    fn test_r8_m3_locked_generation_reader_manifest_lock_paths_and_concurrency() {
        let dir = TestTempDir::new("r8-m3-locked-reader");
        let summary_path = dir.path().join("conn-007.summary.receipt.json");
        let enc_path = dir.path().join("conn-007.audit.enc");
        let key_path = dir.path().join("conn-007.audit.key");

        // 1. `generation_manifest_and_lock_paths` exact path convention.
        let (expected_manifest, expected_lock) =
            generation_manifest_and_lock_paths(&summary_path).expect("valid manifest/lock paths");
        assert_eq!(expected_manifest, dir.path().join(".conn-007.gen.json"));
        assert_eq!(expected_lock, dir.path().join(".conn-007.gen.lock"));
        assert!(generation_manifest_and_lock_paths(Path::new("/")).is_none());

        // 2. Standalone non-manifest compatibility bundle reads cleanly WITHOUT creating `.gen.lock`.
        let standalone_sum = b"{\"standalone\":true}\n";
        let standalone_enc = b"NLDRAUD1-standalone";
        let standalone_key = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n";
        write_private_file_atomic(&summary_path, standalone_sum).unwrap();
        write_private_file_atomic(&enc_path, standalone_enc).unwrap();
        write_private_file_atomic(&key_path, standalone_key).unwrap();
        let standalone = read_verified_generation_bundle(&summary_path, &enc_path, &key_path)
            .expect("standalone bundle without manifest must read cleanly");
        assert_eq!(standalone.summary_path, summary_path);
        assert_eq!(standalone.enc_path, enc_path);
        assert_eq!(standalone.key_path, key_path);
        assert_eq!(standalone.summary_bytes, standalone_sum);
        assert_eq!(standalone.enc_bytes, standalone_enc);
        assert_eq!(standalone.key_bytes.as_slice(), standalone_key);
        assert!(
            format!("{standalone:?}").contains("<redacted>"),
            "Debug impl must redact key_bytes"
        );
        assert!(
            !expected_lock.exists(),
            "reading standalone bundle without manifest must not create stray lockfile"
        );

        // 3. Publish generation v1 -> publisher creates `.conn-007.gen.lock` and `.conn-007.gen.json`,
        //    and `read_verified_generation_bundle` reads exact pinned generation bytes even if
        //    compatibility files are corrupted on disk.
        let v1_sum = b"GEN:100";
        let v1_enc = b"GEN:100";
        let v1_key = format!("{:064x}\n", 100u32);
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_sum,
            v1_enc,
            v1_key.as_bytes(),
        )
        .expect("v1 publish must succeed");
        assert!(expected_manifest.is_file());
        #[cfg(unix)]
        assert!(expected_lock.is_file(), "publisher must use .<stem>.gen.lock");

        fs::write(&enc_path, b"CORRUPTED-COMPAT-ENC").unwrap();
        let pinned = read_verified_generation_bundle(&summary_path, &enc_path, &key_path)
            .expect("locked reader must read pinned generation cleanly");
        assert_ne!(pinned.summary_path, summary_path);
        assert_eq!(pinned.summary_bytes, v1_sum);
        assert_eq!(pinned.enc_bytes, v1_enc);
        assert_eq!(pinned.key_bytes.as_slice(), v1_key.as_bytes());

        // 4. Tampered generation file MUST fail SHA-384 check inside `read_verified_generation_bundle`.
        let orig_gen_enc = pinned.enc_bytes.clone();
        fs::write(&pinned.enc_path, b"TAMPERED-PINNED-ENC").unwrap();
        let err_tamper = read_verified_generation_bundle(&summary_path, &enc_path, &key_path)
            .expect_err("tampered pinned generation file must fail SHA-384 check");
        assert!(format!("{err_tamper:#}").contains("SHA-384 mismatch"));
        fs::write(&pinned.enc_path, &orig_gen_enc).unwrap();

        // 5. On Unix, holding `LOCK_SH` blocks concurrent publisher until reader drops the lock,
        //    and multi-threaded concurrent writers + locked readers NEVER observe NotFound or mixed gens!
        #[cfg(unix)]
        {
            use std::sync::{
                Arc,
                atomic::{AtomicBool, Ordering},
            };

            let shared_guard = acquire_bundle_flock_shared(&expected_lock, false)
                .expect("acquire shared flock")
                .expect("lock file exists");
            let writer_done = Arc::new(AtomicBool::new(false));
            let writer_done_bg = Arc::clone(&writer_done);
            let d = dir.path().to_path_buf();
            let s = summary_path.clone();
            let e = enc_path.clone();
            let k = key_path.clone();
            let writer_handle = std::thread::spawn(move || {
                let key_hex = format!("{:064x}\n", 200u32);
                persist_summary_and_audit_bundle_atomic(
                    &d,
                    &s,
                    &e,
                    &k,
                    b"GEN:200",
                    b"GEN:200",
                    key_hex.as_bytes(),
                )
                .expect("writer completes once shared lock released");
                writer_done_bg.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert!(
                !writer_done.load(Ordering::SeqCst),
                "publisher MUST block on LOCK_EX while reader holds LOCK_SH"
            );
            drop(shared_guard);
            writer_handle.join().expect("writer thread panicked");
            assert!(writer_done.load(Ordering::SeqCst));

            // Stress test: concurrent writers and locked readers MUST NEVER observe errors or mixed gens!
            let stop = Arc::new(AtomicBool::new(false));
            let mut reader_handles = Vec::new();
            for _ in 0..3 {
                let stop_r = Arc::clone(&stop);
                let rs = summary_path.clone();
                let re = enc_path.clone();
                let rk = key_path.clone();
                reader_handles.push(std::thread::spawn(move || {
                    let mut reads = 0usize;
                    while !stop_r.load(Ordering::Relaxed) || reads < 5 {
                        let b = read_verified_generation_bundle(&rs, &re, &rk)
                            .expect("locked reader must never hit NotFound or torn gen");
                        assert_eq!(b.summary_bytes, b.enc_bytes);
                        let tag_str = std::str::from_utf8(&b.summary_bytes).unwrap();
                        let tag: u32 = tag_str.strip_prefix("GEN:").unwrap().parse().unwrap();
                        assert_eq!(
                            b.key_bytes.as_slice(),
                            format!("{:064x}\n", tag).as_bytes(),
                            "pinned key must match pinned summary/enc generation"
                        );
                        reads += 1;
                    }
                }));
            }
            let mut writer_handles = Vec::new();
            for tid in 1u32..=3 {
                let d = dir.path().to_path_buf();
                let ws = summary_path.clone();
                let we = enc_path.clone();
                let wk = key_path.clone();
                writer_handles.push(std::thread::spawn(move || {
                    for iter in 0..6u32 {
                        let tag = tid * 100 + iter;
                        let body = format!("GEN:{tag}");
                        let key_hex = format!("{:064x}\n", tag);
                        persist_summary_and_audit_bundle_atomic(
                            &d,
                            &ws,
                            &we,
                            &wk,
                            body.as_bytes(),
                            body.as_bytes(),
                            key_hex.as_bytes(),
                        )
                        .expect("concurrent writer must succeed");
                    }
                }));
            }
            for wh in writer_handles {
                wh.join().expect("writer panicked");
            }
            stop.store(true, Ordering::SeqCst);
            for rh in reader_handles {
                rh.join().expect("reader panicked");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r8_m4_sync_dir_file_propagates_einval_erofs_unsupported_and_preserves_rollback_backup() {
        use std::os::fd::FromRawFd as _;

        let dir = TestTempDir::new("r8-m4-dir-sync");

        // 1. `check_dir_sync_result` MUST propagate EINVAL, EROFS, ENOTSUP, EOPNOTSUPP, and Unsupported!
        for err in [
            io::Error::from_raw_os_error(libc::EINVAL),
            io::Error::from_raw_os_error(libc::EROFS),
            io::Error::from_raw_os_error(libc::ENOTSUP),
            io::Error::from_raw_os_error(libc::EOPNOTSUPP),
            io::Error::new(io::ErrorKind::Unsupported, "fsync unsupported"),
        ] {
            assert!(
                check_dir_sync_result(Err(err), dir.path(), "test rollback dir").is_err(),
                "sync_dir_file MUST NOT convert EINVAL/EROFS/Unsupported into Ok(())"
            );
        }

        // 2. Real kernel `fsync` on a POSIX pipe fd returns `EINVAL` -> `sync_dir_file` MUST return Err!
        let mut fds = [0 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-element array for `libc::pipe`.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: both pipe fds were just returned by `libc::pipe`.
        let pipe_read = unsafe { fs::File::from_raw_fd(fds[0]) };
        let _pipe_write = unsafe { fs::File::from_raw_fd(fds[1]) };
        let pipe_err = sync_dir_file(&pipe_read, dir.path(), "pipe-einval-test")
            .expect_err("sync_dir_file on pipe fd (real kernel EINVAL) MUST return Err");
        assert!(format!("{pipe_err:#}").contains("failed to fsync"));

        // 3. Rollback receiving EINVAL on directory fsync MUST preserve the `.conn-backup-*` dir!
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        write_private_file_atomic(&enc_path, b"v1-enc").unwrap();
        write_private_file_atomic(&key_path, b"v1-key").unwrap();
        write_private_file_atomic(&summary_path, b"v1-sum").unwrap();

        let err = commit_generation_files_atomic(
            dir.path(),
            &[
                (&enc_path, b"v2-enc", "encrypted audit archive"),
                (&key_path, b"v2-key", "audit archive key"),
                (&summary_path, b"v2-sum", "summary receipt"),
            ],
            GenerationFault::FailBeforeRenameIndexAndRollbackEinval(1),
        )
        .expect_err("rollback EINVAL dir fsync must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("intact previous generation preserved in")
                && msg.contains(".conn-backup-"),
            "error must report preserved backup dir on EINVAL rollback sync failure: {msg}"
        );
        let preserved_backups: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".conn-backup-"))
            })
            .collect();
        assert_eq!(
            preserved_backups.len(),
            1,
            "backup dir MUST be preserved when rollback dir sync returns EINVAL"
        );
    }

    #[test]
    fn test_r8_m5_safe_previous_gen_cleanup_and_strict_gen_dir_name() {
        // 1. Strict `is_valid_gen_dir_name` format checks.
        assert!(is_valid_gen_dir_name(
            ".conn-001.gen-42-0123456789abcdef0123456789abcdef",
            "conn-001"
        ));
        for bad in [
            ".conn-001.gen-unrelated",
            ".conn-001.gen-42-short",
            ".conn-001.gen-42-0123456789ABCDEF0123456789abcdef", // uppercase hex
            ".conn-001.gen-42-0123456789abcdef0123456789abcdef00", // 34 hex chars
            ".conn-001.gen-abc-0123456789abcdef0123456789abcdef", // non-digit pid
            ".conn-001.gen--0123456789abcdef0123456789abcdef", // empty pid
            ".conn-001.gen-42-0123456789abcdef0123456789abcdef-extra",
            ".conn-002.gen-42-0123456789abcdef0123456789abcdef", // wrong stem
            "../.conn-001.gen-42-0123456789abcdef0123456789abcdef",
        ] {
            assert!(
                !is_valid_gen_dir_name(bad, "conn-001"),
                "invalid generation dir name {bad:?} MUST be rejected"
            );
        }

        let dir = TestTempDir::new("r8-m5-safe-cleanup");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        // 2. Publish v1, plant an unexpected file AND subdirectory inside v1's gen dir, then publish v2:
        //    the 3 known artifacts are unlinked, while unexpected files & subdirs MUST survive!
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            b"v1-sum",
            b"v1-enc",
            v1_key,
        )
        .unwrap();
        let (g1_sum, g1_enc, g1_key) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        let g1_dir = g1_sum.parent().unwrap().to_path_buf();
        let unexpected_file = g1_dir.join("unrelated-user-file.txt");
        let unexpected_sub = g1_dir.join("unrelated-subdir");
        let unexpected_nested = unexpected_sub.join("nested.txt");
        fs::write(&unexpected_file, b"DO-NOT-DELETE").unwrap();
        fs::create_dir(&unexpected_sub).unwrap();
        fs::write(&unexpected_nested, b"DO-NOT-DELETE-NESTED").unwrap();

        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            b"v2-sum",
            b"v2-enc",
            v2_key,
        )
        .unwrap();
        assert!(!g1_sum.exists(), "known summary artifact must be unlinked");
        assert!(!g1_enc.exists(), "known enc artifact must be unlinked");
        assert!(!g1_key.exists(), "known key artifact must be unlinked");
        assert_eq!(
            fs::read(&unexpected_file).unwrap(),
            b"DO-NOT-DELETE",
            "unexpected file inside old gen dir MUST survive cleanup"
        );
        assert_eq!(
            fs::read(&unexpected_nested).unwrap(),
            b"DO-NOT-DELETE-NESTED",
            "unexpected subdirectory inside old gen dir MUST survive cleanup"
        );

        // 3. Stale/mismatched previous manifest pointing at a different bundle's identity MUST NOT
        //    authorize deleting that directory!
        let other_gen_name = ".conn-001.gen-999-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let other_gen_dir = dir.path().join(other_gen_name);
        fs::create_dir(&other_gen_dir).unwrap();
        let other_sum = other_gen_dir.join(GEN_SUMMARY_FILENAME);
        fs::write(&other_sum, b"other-bundle-summary").unwrap();
        let (manifest_path, _) = generation_manifest_and_lock_paths(&summary_path).unwrap();
        let mismatched_manifest = BundleGenerationManifest {
            version: BUNDLE_GEN_MANIFEST_VERSION,
            generation_dir: other_gen_name.to_string(),
            summary_sha384: hex::encode(sha384_bytes(b"other-bundle-summary")),
            enc_sha384: hex::encode(sha384_bytes(b"other")),
            key_sha384: hex::encode(sha384_bytes(b"other")),
            summary_file_name: Some("conn-001.summary.receipt.json".to_string()),
            enc_file_name: Some("different-bundle.audit.enc".to_string()),
            key_file_name: Some("conn-001.audit.key".to_string()),
        };
        write_private_file_atomic(
            &manifest_path,
            &serde_json::to_vec_pretty(&mismatched_manifest).unwrap(),
        )
        .unwrap();
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            b"v3-sum",
            b"v3-enc",
            v2_key,
        )
        .unwrap();
        assert!(
            other_sum.is_file(),
            "directory referenced by manifest with mismatched bundle identity MUST NOT be deleted"
        );
    }

    #[test]
    fn test_r8_m8_prevalidate_rejects_positional_array_structs() {
        let kp = PqDualKeypair::generate().unwrap();
        let e1 = make_turn_entry(1, b"hello", b"world");
        let e2 = make_turn_entry(2, b"foo", b"bar");
        let root = compute_merkle_root_sha384(&[
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&e2.leaf),
        ]);
        let sum = SignedSummaryReceipt::sign(make_sample_summary(2, root, None, None), &kp).unwrap();
        let arch = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: sum.payload.conn_id,
            turns: vec![e1, e2],
        };
        let bundle = reveal_turns_from_archive(&sum, &arch, &[1]).unwrap();
        assert!(
            !bundle.revealed_turns[0].merkle_proof.steps.is_empty(),
            "2-turn bundle exercises non-empty MerkleProof steps"
        );

        // Sanity: valid object-form bundle (including explicit `null` optional UTF-8 fields) passes!
        let mut valid_with_nulls = serde_json::to_value(&bundle).unwrap();
        valid_with_nulls["revealed_turns"][0]["request_body_utf8"] = serde_json::Value::Null;
        let valid_bytes = serde_json::to_vec(&valid_with_nulls).unwrap();
        assert_eq!(
            parse_revealed_turns_bundle_bounded(&valid_bytes).unwrap().revealed_turns[0].request_body_utf8,
            None
        );

        let zero_sha = "00".repeat(48);
        let empty_tools = empty_tool_calls_digest_sha384_hex();

        // 1. Positional array at root (`RevealedTurnsBundle`) MUST be rejected!
        let pos_root = format!(r#"["noldor-reveal-v1","{zero_sha}",[]]"#);
        let err_root = parse_revealed_turns_bundle_bounded(pos_root.as_bytes())
            .expect_err("positional-array root RevealedTurnsBundle MUST fail pre-validation");
        assert!(format!("{err_root:#}").contains("root must be an object"));

        // 2. Positional array for `revealed_turns` element (`RevealedTurn`) MUST be rejected!
        let pos_turn = format!(
            r#"{{"protocol":"noldor-reveal-v1","summary_merkle_root_sha384":"{zero_sha}","revealed_turns":[[{{}},{{}},"",""]]}}"#
        );
        let err_turn = parse_revealed_turns_bundle_bounded(pos_turn.as_bytes())
            .expect_err("positional-array RevealedTurn MUST fail pre-validation");
        assert!(format!("{err_turn:#}").contains("revealed_turns must be a JSON object"));

        // 3. Positional array for `leaf` (`TurnLeafRecord`) MUST be rejected (even with huge escaped string)!
        let pos_leaf = format!(
            r#"{{"protocol":"noldor-reveal-v1","summary_merkle_root_sha384":"{zero_sha}","revealed_turns":[{{"leaf":[1,"{}","{zero_sha}","{zero_sha}","gpt-5.4","high","{empty_tools}"],"merkle_proof":{{"leaf_index":0,"total_leaves":1,"steps":[]}},"request_body_b64":"","response_body_b64":""}}]}}"#,
            "\\u0041".repeat(MAX_LEAF_REQUEST_LINE_BYTES + 16),
        );
        let err_leaf = parse_revealed_turns_bundle_bounded(pos_leaf.as_bytes())
            .expect_err("positional-array TurnLeafRecord MUST fail pre-validation");
        assert!(format!("{err_leaf:#}").contains("field 'leaf' must be a JSON object"));

        // 4. Positional array for `leaf` hidden behind unicode-escaped key `"\u006ceaf"` MUST be rejected!
        let escaped_key_leaf = pos_leaf.replacen("\"leaf\":", "\"\\u006ceaf\":", 1);
        let err_esc_leaf = parse_revealed_turns_bundle_bounded(escaped_key_leaf.as_bytes())
            .expect_err("unicode-escaped positional-array leaf MUST fail pre-validation");
        assert!(format!("{err_esc_leaf:#}").contains("field 'leaf' must be a JSON object"));

        // 5. Positional array for `merkle_proof` (`MerkleProof`) MUST be rejected!
        let pos_proof = format!(
            r#"{{"protocol":"noldor-reveal-v1","summary_merkle_root_sha384":"{zero_sha}","revealed_turns":[{{"leaf":{{"turn_index":1,"request_line":"POST /v1 HTTP/1.1","request_body_sha384":"{zero_sha}","response_body_sha384":"{zero_sha}","canonical_model":"m","reasoning_effort":"low","tool_calls_digest_sha384":"{empty_tools}"}},"merkle_proof":[0,1,[]],"request_body_b64":"","response_body_b64":""}}]}}"#
        );
        let err_proof = parse_revealed_turns_bundle_bounded(pos_proof.as_bytes())
            .expect_err("positional-array MerkleProof MUST fail pre-validation");
        assert!(format!("{err_proof:#}").contains("field 'merkle_proof' must be a JSON object"));

        // 6. Positional array for `steps` element (`MerkleProofStep`) MUST be rejected!
        let pos_step = format!(
            r#"{{"protocol":"noldor-reveal-v1","summary_merkle_root_sha384":"{zero_sha}","revealed_turns":[{{"leaf":{{"turn_index":1,"request_line":"POST /v1 HTTP/1.1","request_body_sha384":"{zero_sha}","response_body_sha384":"{zero_sha}","canonical_model":"m","reasoning_effort":"low","tool_calls_digest_sha384":"{empty_tools}"}},"merkle_proof":{{"leaf_index":0,"total_leaves":2,"steps":[["{}",false]]}},"request_body_b64":"","response_body_b64":""}}]}}"#,
            "\\u0030".repeat(MAX_HEX_DIGEST_FIELD_LEN + 16),
        );
        let err_step = parse_revealed_turns_bundle_bounded(pos_step.as_bytes())
            .expect_err("positional-array MerkleProofStep MUST fail pre-validation");
        assert!(format!("{err_step:#}").contains("MerkleProof steps must be a JSON object"));
    }

    #[test]
    fn test_r8_m11_local_audit_archive_bounded_turns_deserializer() {
        let zero_sha = "00".repeat(48);
        let empty_tools = empty_tool_calls_digest_sha384_hex();
        let single_turn = format!(
            r#"{{"leaf":{{"turn_index":1,"request_line":"POST /v1 HTTP/1.1","request_body_sha384":"{zero_sha}","response_body_sha384":"{zero_sha}","canonical_model":"m","reasoning_effort":"low","tool_calls_digest_sha384":"{empty_tools}"}},"request_body_encoding":"identity","request_body_zstd_b64":"","response_body_zstd_b64":""}}"#
        );

        let mut raw_json =
            String::with_capacity((single_turn.len() + 1) * (MAX_SUMMARY_TURNS + 2) + 128);
        raw_json.push_str(r#"{"version":1,"host":"api.openai.com","conn_id":1,"turns":["#);
        for i in 0..=MAX_SUMMARY_TURNS {
            if i > 0 {
                raw_json.push(',');
            }
            raw_json.push_str(&single_turn);
        }
        raw_json.push_str("]}");

        // 1. Direct serde deserialization MUST stop immediately at MAX_SUMMARY_TURNS.
        let err_de = serde_json::from_str::<LocalAuditArchive>(&raw_json)
            .expect_err("LocalAuditArchive with MAX_SUMMARY_TURNS + 1 turns MUST fail deserialization");
        assert!(
            err_de.to_string().contains("exceeds maximum allowed"),
            "unexpected LocalAuditArchive deserializer error: {err_de}"
        );

        // 2. End-to-end `decrypt_audit_archive` MUST reject an encrypted payload with > MAX_SUMMARY_TURNS
        //    during JSON deserialization before allocating beyond the cap!
        let key = generate_audit_key().unwrap();
        let compressed = zstd::encode_all(raw_json.as_bytes(), 1).unwrap();
        let nonce_bytes = [0x42u8; AES_GCM_NONCE_LEN];
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()));
        let ct = cipher
            .encrypt(
                Nonce::from_slice(&nonce_bytes),
                Payload {
                    msg: compressed.as_slice(),
                    aad: AUDIT_ENC_AAD,
                },
            )
            .unwrap();
        let mut enc_payload = Vec::with_capacity(AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + ct.len());
        enc_payload.extend_from_slice(AUDIT_ENC_MAGIC);
        enc_payload.extend_from_slice(&nonce_bytes);
        enc_payload.extend_from_slice(&ct);

        let err_dec = decrypt_audit_archive(&enc_payload, &key)
            .expect_err("decrypt_audit_archive MUST reject > MAX_SUMMARY_TURNS during deserialization");
        assert!(
            format!("{err_dec:#}").contains("exceeds maximum allowed"),
            "unexpected decrypt_audit_archive error: {err_dec:#}"
        );
    }

    #[test]
    fn test_r8_m12_rejects_split_directory_bundle_before_publication() {
        let dir_a = TestTempDir::new("r8-m12-dir-a");
        let dir_b = TestTempDir::new("r8-m12-dir-b");

        let sum_a = dir_a.path().join("conn-001.summary.receipt.json");
        let enc_b = dir_b.path().join("conn-001.audit.enc");
        let key_a = dir_a.path().join("conn-001.audit.key");
        let key_b = dir_b.path().join("conn-001.audit.key");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        // Split enc_path into dir_b -> MUST fail before creating any manifest, lockfile, or files!
        let err_split_enc = persist_summary_and_audit_bundle_atomic(
            dir_a.path(),
            &sum_a,
            &enc_b,
            &key_a,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("split-directory bundle (enc in dir_b) MUST be rejected before publication");
        assert!(format!("{err_split_enc:#}").contains("same parent directory"));

        // Split key_path into dir_b -> MUST fail too!
        let enc_a = dir_a.path().join("conn-001.audit.enc");
        let err_split_key = persist_summary_and_audit_bundle_atomic(
            dir_a.path(),
            &sum_a,
            &enc_a,
            &key_b,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("split-directory bundle (key in dir_b) MUST be rejected before publication");
        assert!(format!("{err_split_key:#}").contains("same parent directory"));

        // Verify ZERO files, manifests, lockfiles, or generation dirs were created in dir_a or dir_b!
        assert_eq!(fs::read_dir(dir_a.path()).unwrap().count(), 0);
        assert_eq!(fs::read_dir(dir_b.path()).unwrap().count(), 0);

        // Symlinked parent alias pointing to the SAME canonical directory MUST succeed and resolve!
        #[cfg(unix)]
        {
            let link_parent = TestTempDir::new("r8-m12-link-parent");
            let alias_dir = link_parent.path().join("alias-to-a");
            std::os::unix::fs::symlink(dir_a.path(), &alias_dir).unwrap();
            let enc_via_alias = alias_dir.join("conn-001.audit.enc");
            persist_summary_and_audit_bundle_atomic(
                dir_a.path(),
                &sum_a,
                &enc_via_alias,
                &key_a,
                b"alias-sum",
                b"alias-enc",
                valid_key,
            )
            .expect("canonical same-parent symlink alias must publish cleanly");
            let loaded = read_verified_generation_bundle(&sum_a, &enc_via_alias, &key_a)
                .expect("canonical same-parent alias must resolve through manifest");
            assert_eq!(loaded.summary_bytes, b"alias-sum");
            assert_eq!(loaded.enc_bytes, b"alias-enc");
        }
    }

    #[test]
    fn test_r8_l13_unified_strict_validate_task_id() {
        // 1. Direct `validate_task_id` checks matching live protocol rules (1..=128 printable ASCII 0x21..=0x7E).
        assert_eq!(MAX_TASK_ID_BYTES, 128);
        validate_task_id("a").expect("1-byte ASCII task_id valid");
        validate_task_id(&"x".repeat(128)).expect("128-byte ASCII task_id valid");
        validate_task_id("task_01-foo.bar:~!#$%").expect("printable ASCII punctuation valid");

        for bad in [
            "".to_string(),
            "x".repeat(129),
            "x".repeat(256),
            " ".to_string(),
            "task 1".to_string(),
            "task\t1".to_string(),
            "task\n1".to_string(),
            "task\r1".to_string(),
            "task\x001".to_string(),
            "task\x1f1".to_string(),
            "task\x7f1".to_string(),
            "task-é".to_string(),
            "task-🚀".to_string(),
        ] {
            assert!(
                validate_task_id(&bad).is_err(),
                "validate_task_id MUST reject {bad:?}"
            );
        }

        // 2. Offline `SignedSummaryReceipt::verify` enforces the exact same 128-byte printable ASCII rules!
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();
        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let base = make_sample_summary(1, root, None, None);

        let mut ok_128 = base.clone();
        ok_128.task_id = Some("a".repeat(128));
        SignedSummaryReceipt::sign(ok_128, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect("128-byte ASCII task_id must pass SignedSummaryReceipt::verify");

        for bad_offline in ["a".repeat(129), "task-é".to_string(), "task-🚀".to_string(), "task\x7fid".to_string()] {
            let mut bad_sum = base.clone();
            bad_sum.task_id = Some(bad_offline.clone());
            let err = SignedSummaryReceipt::sign(bad_sum, &kp)
                .unwrap()
                .verify(Some(&vk))
                .expect_err(&format!(
                    "SignedSummaryReceipt::verify MUST reject {bad_offline:?}"
                ));
            assert!(
                format!("{err:#}").contains("invalid task_id"),
                "unexpected offline task_id error: {err:#}"
            );
        }
    }

    #[test]
    fn test_r9_m3_direct_read_vs_first_publication_race_retries_under_shared_lock() {
        let dir = TestTempDir::new("r9-m3-first-pub-race");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        let v1_sum = b"{\"gen\":1,\"summary\":\"v1\"}\n";
        let v1_enc = b"NLDRAUD1-v1-standalone";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let v2_sum = b"{\"gen\":2,\"summary\":\"v2\"}\n";
        let v2_enc = b"NLDRAUD1-v2-published";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";

        // 1. Standalone v1 bundle (no manifest, no lockfile): first publisher upgrades to v2
        //    right AFTER reader opens & reads v1 summary_path (before reading enc_path/key_path).
        //    Direct read would return torn Ok(v1_sum, v2_enc, v2_key); reader MUST detect that
        //    `.gen.lock`/`.gen.json` appeared, retry under LOCK_SH, and return consistent v2!
        write_private_file_atomic(&summary_path, v1_sum).unwrap();
        write_private_file_atomic(&enc_path, v1_enc).unwrap();
        write_private_file_atomic(&key_path, v1_key).unwrap();

        let d1 = dir.path().to_path_buf();
        let s1 = summary_path.clone();
        let e1 = enc_path.clone();
        let k1 = key_path.clone();
        let bundle_ok_race = read_verified_generation_bundle_inner(
            &summary_path,
            &enc_path,
            &key_path,
            Some(Box::new(move || {
                persist_summary_and_audit_bundle_atomic(
                    &d1, &s1, &e1, &k1, v2_sum, v2_enc, v2_key,
                )
                .expect("concurrent first publication must succeed");
            })),
        )
        .expect("torn Ok first-publication race must retry under LOCK_SH and return v2");
        assert_ne!(bundle_ok_race.summary_path, summary_path);
        assert_eq!(bundle_ok_race.summary_bytes, v2_sum);
        assert_eq!(bundle_ok_race.enc_bytes, v2_enc);
        assert_eq!(bundle_ok_race.key_bytes.as_slice(), v2_key);

        // 2. Direct read returning Err (top-level enc_path disappears mid-read during first
        //    publication) MUST ALSO detect `.gen.lock`/`.gen.json`, retry under LOCK_SH, and
        //    succeed with consistent v2 from the immutable generation directory!
        let dir2 = TestTempDir::new("r9-m3-first-pub-err-race");
        let sum2 = dir2.path().join("conn-002.summary.receipt.json");
        let enc2 = dir2.path().join("conn-002.audit.enc");
        let key2 = dir2.path().join("conn-002.audit.key");
        write_private_file_atomic(&sum2, v1_sum).unwrap();
        write_private_file_atomic(&enc2, v1_enc).unwrap();
        write_private_file_atomic(&key2, v1_key).unwrap();

        let d2 = dir2.path().to_path_buf();
        let s2 = sum2.clone();
        let e2 = enc2.clone();
        let k2 = key2.clone();
        let bundle_err_race = read_verified_generation_bundle_inner(
            &sum2,
            &enc2,
            &key2,
            Some(Box::new(move || {
                persist_summary_and_audit_bundle_atomic(
                    &d2, &s2, &e2, &k2, v2_sum, v2_enc, v2_key,
                )
                .expect("concurrent first publication must succeed");
                // Remove top-level enc2 so the in-flight unlocked direct read fails with NotFound!
                fs::remove_file(&e2).expect("remove top-level enc2 to force direct read Err");
            })),
        )
        .expect("Err direct-read race must retry under LOCK_SH and recover consistent v2");
        assert_ne!(bundle_err_race.summary_path, sum2);
        assert_eq!(bundle_err_race.summary_bytes, v2_sum);
        assert_eq!(bundle_err_race.enc_bytes, v2_enc);
        assert_eq!(bundle_err_race.key_bytes.as_slice(), v2_key);
    }

    #[test]
    fn test_r9_m4_read_verified_summary_receipt_manifest_aware_without_private_key_and_race_retry()
    {
        let dir = TestTempDir::new("r9-m4-summary-reader");
        let summary_path = dir.path().join("conn-009.summary.receipt.json");
        let enc_path = dir.path().join("conn-009.audit.enc");
        let key_path = dir.path().join("conn-009.audit.key");
        let (_, lock_path) = generation_manifest_and_lock_paths(&summary_path).unwrap();

        // 1. Standalone summary receipt (no manifest) reads directly without creating `.gen.lock`.
        let v1_sum = b"{\"gen\":1,\"summary\":\"standalone\"}\n";
        write_private_file_atomic(&summary_path, v1_sum).unwrap();
        let (resolved_standalone, bytes_standalone) =
            read_verified_summary_receipt(&summary_path).expect("standalone summary must read");
        assert_eq!(resolved_standalone, summary_path);
        assert_eq!(bytes_standalone, v1_sum);
        assert!(
            !lock_path.exists(),
            "reading standalone summary without manifest must not create stray lockfile"
        );

        // 2. Publish v1, then inject post-rename manifest sync failure on v2 (leaving top-level
        //    `summary_path` on v1 while `.gen.json` points to v2): `read_verified_summary_receipt`
        //    MUST select v2 — matching `read_verified_generation_bundle`!
        let v1_enc = b"NLDRAUD1-m4-v1";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let v2_sum = b"{\"gen\":2,\"summary\":\"v2-post-rename-sync-err\"}\n";
        let v2_enc = b"NLDRAUD1-m4-v2";
        let v2_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";

        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_sum,
            v1_enc,
            v1_key,
        )
        .unwrap();
        assert!(
            persist_summary_and_audit_bundle_atomic_inner(
                dir.path(),
                &summary_path,
                &enc_path,
                &key_path,
                v2_sum,
                v2_enc,
                v2_key,
                GenerationFault::FailManifestPostRenameSync,
            )
            .is_err()
        );
        // Top-level compatibility receipt is still v1, while manifest points at v2!
        assert_eq!(fs::read(&summary_path).unwrap(), v1_sum);
        let reveal_bundle =
            read_verified_generation_bundle(&summary_path, &enc_path, &key_path).unwrap();
        let (verify_path, verify_bytes) =
            read_verified_summary_receipt(&summary_path).expect("summary reader must resolve v2");
        assert_eq!(verify_path, reveal_bundle.summary_path);
        assert_eq!(verify_bytes, v2_sum);

        // 3. Delete BOTH top-level AND generation-dir `audit.enc` and `audit.key`:
        //    `read_verified_summary_receipt` MUST STILL SUCCEED without requiring private audit files!
        fs::remove_file(&enc_path).unwrap();
        fs::remove_file(&key_path).unwrap();
        fs::remove_file(&reveal_bundle.enc_path).unwrap();
        fs::remove_file(&reveal_bundle.key_path).unwrap();
        let (verify_path_no_key, verify_bytes_no_key) =
            read_verified_summary_receipt(&summary_path)
                .expect("summary reader MUST succeed without audit.key or audit.enc");
        assert_eq!(verify_path_no_key, reveal_bundle.summary_path);
        assert_eq!(verify_bytes_no_key, v2_sum);

        // 4. Non-matching summary basename sharing the same stem (`conn-009.json`) falls back to
        //    reading `conn-009.json` directly instead of returning `conn-009.summary.receipt.json`.
        let other_sum_path = dir.path().join("conn-009.json");
        let other_sum_bytes = b"{\"other\":true}\n";
        write_private_file_atomic(&other_sum_path, other_sum_bytes).unwrap();
        let (other_resolved, other_bytes) = read_verified_summary_receipt(&other_sum_path)
            .expect("non-matching summary basename must fall back to direct read");
        assert_eq!(other_resolved, other_sum_path);
        assert_eq!(other_bytes, other_sum_bytes);

        // 5. Tampering with the generation summary file MUST fail closed on SHA-384!
        fs::write(&verify_path_no_key, b"{\"tampered\":true}\n").unwrap();
        let err_tamper = read_verified_summary_receipt(&summary_path)
            .expect_err("tampered generation summary must fail SHA-384 verification");
        assert!(format!("{err_tamper:#}").contains("SHA-384 mismatch"));

        // 6. First-publication race on `read_verified_summary_receipt`: both Ok and Err direct
        //    reads retry under LOCK_SH when `.gen.lock`/`.gen.json` appear!
        let race_dir = TestTempDir::new("r9-m4-summary-race");
        let r_sum = race_dir.path().join("race.summary.receipt.json");
        let r_enc = race_dir.path().join("race.audit.enc");
        let r_key = race_dir.path().join("race.audit.key");
        let d_a = race_dir.path().to_path_buf();
        let s_a = r_sum.clone();
        let e_a = r_enc.clone();
        let k_a = r_key.clone();
        // `r_sum` does not exist yet -> direct read returns Err(NotFound), hook publishes v2 -> retry succeeds!
        let (r_path, r_bytes) = read_verified_summary_receipt_inner(
            &r_sum,
            Some(Box::new(move || {
                persist_summary_and_audit_bundle_atomic(
                    &d_a, &s_a, &e_a, &k_a, v2_sum, v2_enc, v2_key,
                )
                .unwrap();
            })),
        )
        .expect("Err direct-read race must retry under LOCK_SH and return published summary");
        assert_ne!(r_path, r_sum);
        assert_eq!(r_bytes, v2_sum);

        // Also test the Ok direct-read race: standalone v1 exists, hook publishes v2 after direct read -> retry returns v2!
        let race_dir_ok = TestTempDir::new("r9-m4-summary-race-ok");
        let r_sum2 = race_dir_ok.path().join("race2.summary.receipt.json");
        let r_enc2 = race_dir_ok.path().join("race2.audit.enc");
        let r_key2 = race_dir_ok.path().join("race2.audit.key");
        write_private_file_atomic(&r_sum2, v1_sum).unwrap();
        let d_b = race_dir_ok.path().to_path_buf();
        let s_b = r_sum2.clone();
        let e_b = r_enc2.clone();
        let k_b = r_key2.clone();
        let (r_path2, r_bytes2) = read_verified_summary_receipt_inner(
            &r_sum2,
            Some(Box::new(move || {
                persist_summary_and_audit_bundle_atomic(
                    &d_b, &s_b, &e_b, &k_b, v2_sum, v2_enc, v2_key,
                )
                .unwrap();
            })),
        )
        .expect("Ok direct-read race must retry under LOCK_SH and return published summary");
        assert_ne!(r_path2, r_sum2);
        assert_eq!(r_bytes2, v2_sum);
    }

    #[cfg(unix)]
    #[test]
    fn test_r9_m5_create_dir_all_private_durable_parent_sync_barrier_and_retry() {
        use std::os::unix::fs::PermissionsExt as _;
        use std::sync::atomic::Ordering;

        struct HookResetGuard;
        impl Drop for HookResetGuard {
            fn drop(&mut self) {
                TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
                    let mut h = hook.borrow_mut();
                    h.fail_on_path = None;
                    h.synced_paths.clear();
                });
            }
        }
        let _reset_guard = HookResetGuard;

        let root_dir = TestTempDir::new("r9-m5-durable-dir");
        let canon_root = fs::canonicalize(root_dir.path()).unwrap();

        // 1. Step-by-step creation of 3 nested missing directories enforces 0o700 on every level
        //    and fsyncs each containing parent directory.
        let before = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        let d1 = root_dir.path().join("lvl-1");
        let d2 = d1.join("lvl-2");
        let d3 = d2.join("lvl-3");
        create_dir_all_private_durable(&d3).expect("durable 3-level creation must succeed");
        let after = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        assert!(
            after.saturating_sub(before) >= 3,
            "expected >= 3 containing-parent fsync calls for 3 created levels (got {})",
            after.saturating_sub(before)
        );
        for d in [&d1, &d2, &d3] {
            assert_eq!(
                fs::metadata(d).unwrap().permissions().mode() & 0o777,
                0o700,
                "created directory {} must have strict 0o700 mode",
                d.display()
            );
        }

        // 2. Retry after a failed containing-parent `fsync` MUST NOT skip the failed durability
        //    barrier on the existing-directory branch!
        let r1 = root_dir.path().join("retry-1");
        let r2 = r1.join("retry-2");
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = Some(canon_root.clone());
            h.synced_paths.clear();
        });
        let err1 = create_dir_all_private_durable(&r2)
            .expect_err("attempt 1 must fail when containing-parent fsync fails");
        assert!(format!("{err1:#}").contains("injected fsync failure"));
        assert!(r1.is_dir(), "mkdirat left r1 visible before parent fsync failed");
        assert!(!r2.exists(), "r2 must not be created after r1 parent fsync failed");

        // Attempt 2 while fault is still active: `r1` now takes the existing-directory branch
        // and MUST STILL fail closed on `canon_root`!
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| hook.borrow_mut().synced_paths.clear());
        let err2 = create_dir_all_private_durable(&r2)
            .expect_err("retry MUST NOT skip failed durability barrier on existing-dir branch");
        assert!(format!("{err2:#}").contains("injected fsync failure"));
        assert!(!r2.exists());

        // Attempt 3 after clearing fault: MUST sync `canon_root`, then durably create & sync `r2`.
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = None;
            h.synced_paths.clear();
        });
        create_dir_all_private_durable(&r2).expect("attempt 3 must succeed after clearing fault");
        let canon_r1 = fs::canonicalize(&r1).unwrap();
        let canon_r2 = fs::canonicalize(&r2).unwrap();
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let synced = &hook.borrow().synced_paths;
            assert!(
                synced.iter().any(|p| p == &canon_root),
                "retry MUST fsync containing parent {} on existing-dir branch (synced={synced:?})",
                canon_root.display()
            );
            assert!(synced.iter().any(|p| p == &canon_r1));
            assert!(synced.iter().any(|p| p == &canon_r2));
        });

        // 3. Final symlink target MUST be rejected!
        let sym_out = root_dir.path().join("sym-out");
        std::os::unix::fs::symlink(&d3, &sym_out).unwrap();
        let err_sym = create_dir_all_private_durable(&sym_out)
            .expect_err("symlink as final output dir MUST be rejected");
        assert!(format!("{err_sym:#}").contains("symlink"));

        // 4. `persist_summary_and_audit_bundle_atomic` uses `create_dir_all_private_durable` for
        //    missing nested output directories.
        let nested_out = root_dir.path().join("bundle-out").join("nested");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let before_bundle = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        persist_summary_and_audit_bundle_atomic(
            &nested_out,
            &nested_out.join("conn-001.summary.receipt.json"),
            &nested_out.join("conn-001.audit.enc"),
            &nested_out.join("conn-001.audit.key"),
            b"sum",
            b"enc",
            valid_key,
        )
        .expect("bundle persist into nested missing dir must succeed durably");
        let after_bundle = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        assert!(after_bundle.saturating_sub(before_bundle) >= 2);
        assert_eq!(
            fs::metadata(root_dir.path().join("bundle-out"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&nested_out).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[test]
    fn test_r9_m6_commit_rollback_removes_newly_installed_directly_and_propagates_without_backup() {
        // 1. Mixed existing + newly installed targets: `enc_path` already exists (backed up in
        //    `.conn-backup-*`), `key_path` is newly installed at idx 1, and commit fails at idx 2
        //    after `key_path` becomes an un-unlinkable directory. Rollback MUST attempt
        //    `fs::remove_file` directly, record the non-NotFound error, PRESERVE `.conn-backup-*`,
        //    and report the rollback error + backup path!
        let dir1 = TestTempDir::new("r9-m6-rollback-backup");
        let enc_path = dir1.path().join("conn-001.audit.enc");
        let key_path = dir1.path().join("conn-001.audit.key");
        let sum_path = dir1.path().join("conn-001.summary.receipt.json");
        write_private_file_atomic(&enc_path, b"v1-enc").unwrap();

        let err1 = commit_generation_files_atomic(
            dir1.path(),
            &[
                (&enc_path, b"v2-enc", "encrypted audit archive"),
                (&key_path, b"v2-key", "audit archive key"),
                (&sum_path, b"v2-sum", "summary receipt"),
            ],
            GenerationFault::FailBeforeRenameIndexAndTargetBecomesDir(2, 1),
        )
        .expect_err("rollback failure on newly installed target MUST fail closed");
        let msg1 = format!("{err1:#}");
        assert!(
            msg1.contains("remove newly created audit archive key")
                && msg1.contains("intact previous generation preserved in")
                && msg1.contains(".conn-backup-"),
            "error must report newly-created removal failure AND preserved backup dir: {msg1}"
        );
        let backups: Vec<PathBuf> = fs::read_dir(dir1.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".conn-backup-"))
            })
            .collect();
        assert_eq!(
            backups.len(),
            1,
            "backup directory MUST NOT be deleted when removing a newly installed target fails"
        );
        // Existing `enc_path` was still restored to v1!
        assert_eq!(fs::read(&enc_path).unwrap(), b"v1-enc");

        // 2. Fresh directory with NO backup directory (`backup_dir_opt == None`): collected
        //    rollback errors MUST STILL be propagated in the returned error!
        let dir2 = TestTempDir::new("r9-m6-rollback-no-backup");
        let f_enc = dir2.path().join("fresh.audit.enc");
        let f_key = dir2.path().join("fresh.audit.key");
        let f_sum = dir2.path().join("fresh.summary.receipt.json");
        let err2 = commit_generation_files_atomic(
            dir2.path(),
            &[
                (&f_enc, b"v1-enc", "encrypted audit archive"),
                (&f_key, b"v1-key", "audit archive key"),
                (&f_sum, b"v1-sum", "summary receipt"),
            ],
            GenerationFault::FailBeforeRenameIndexAndRollbackSync(1),
        )
        .expect_err("fresh commit failure with rollback error must return Err");
        let msg2 = format!("{err2:#}");
        assert!(
            msg2.contains("rollback reported errors")
                && msg2.contains("injected rollback directory fsync failure"),
            "collected rollback errors MUST be propagated even when no backup dir exists: {msg2}"
        );
    }

    #[test]
    fn test_r9_m7_rejects_bundle_destinations_colliding_with_manifest_or_lock_sidecars() {
        let dir = TestTempDir::new("r9-m7-sidecar-collision");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");
        let (manifest_path, lock_path) = generation_manifest_and_lock_paths(&summary_path).unwrap();
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        let lexical_manifest = dir.path().join(".").join(".conn-001.gen.json");
        let cases: [(&Path, &Path, &Path, &str); 5] = [
            (&summary_path, &manifest_path, &key_path, "enc == manifest"),
            (&summary_path, &enc_path, &manifest_path, "key == manifest"),
            (&summary_path, &lock_path, &key_path, "enc == lock"),
            (&summary_path, &enc_path, &lock_path, "key == lock"),
            (
                &summary_path,
                &lexical_manifest,
                &key_path,
                "enc == lexical alias of manifest",
            ),
        ];

        for (s, e, k, desc) in cases {
            let err = persist_summary_and_audit_bundle_atomic(
                dir.path(),
                s,
                e,
                k,
                b"sum",
                b"enc",
                valid_key,
            )
            .expect_err(&format!("sidecar collision ({desc}) MUST be rejected"));
            assert!(
                format!("{err:#}").contains("collides with internal"),
                "unexpected error for {desc}: {err:#}"
            );
        }

        // ZERO files, manifests, lockfiles, or generation dirs may be created on rejection!
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn test_r9_m8_rejects_manifest_collision_between_distinct_summary_basenames() {
        let dir = TestTempDir::new("r9-m8-manifest-owner-collision");
        let sum_a = dir.path().join("run.summary.receipt.json");
        let enc_a = dir.path().join("run.audit.enc");
        let key_a = dir.path().join("run.audit.key");

        let sum_b = dir.path().join("run.json");
        let enc_b = dir.path().join("run2.audit.enc");
        let key_b = dir.path().join("run2.audit.key");

        let a_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let b_key = b"2222222222222222222222222222222222222222222222222222222222222222\n";

        // Both derive the exact same manifest stem `"run"`.
        assert_eq!(
            generation_manifest_and_lock_paths(&sum_a),
            generation_manifest_and_lock_paths(&sum_b)
        );

        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_a,
            &enc_a,
            &key_a,
            b"bundle-a-sum",
            b"bundle-a-enc",
            a_key,
        )
        .expect("bundle A publish must succeed");

        // Bundle B (`run.json`) MUST be rejected under LOCK_EX instead of overwriting `.run.gen.json`!
        let err = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_b,
            &enc_b,
            &key_b,
            b"bundle-b-sum",
            b"bundle-b-enc",
            b_key,
        )
        .expect_err("colliding summary basename sharing stem 'run' MUST be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("already owned by summary receipt")
                && msg.contains("run.summary.receipt.json")
                && msg.contains("run.json"),
            "unexpected manifest collision error: {msg}"
        );

        // Bundle B's files were not written, and Bundle A's generation remains 100% intact!
        assert!(!sum_b.exists());
        assert!(!enc_b.exists());
        assert!(!key_b.exists());
        let loaded_a = read_verified_generation_bundle(&sum_a, &enc_a, &key_a).unwrap();
        assert_eq!(loaded_a.summary_bytes, b"bundle-a-sum");
        assert_eq!(loaded_a.enc_bytes, b"bundle-a-enc");
        assert_eq!(loaded_a.key_bytes.as_slice(), a_key);
        let (_, verified_sum_a) = read_verified_summary_receipt(&sum_a).unwrap();
        assert_eq!(verified_sum_a, b"bundle-a-sum");

        // Republishing Bundle A with its own summary basename still succeeds cleanly!
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_a,
            &enc_a,
            &key_a,
            b"bundle-a-v2-sum",
            b"bundle-a-v2-enc",
            b_key,
        )
        .expect("republishing same summary basename must succeed");
        let loaded_a2 = read_verified_generation_bundle(&sum_a, &enc_a, &key_a).unwrap();
        assert_eq!(loaded_a2.summary_bytes, b"bundle-a-v2-sum");
    }

    #[test]
    fn test_r9_m9_dirs_match_platform_uses_fs_identity_and_exact_missing_suffix() {
        let dir = TestTempDir::new("r9-m9-dir-identity");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        // 1. Unresolved missing suffix components differing ONLY in ASCII case MUST NOT match on
        //    ANY platform (including macOS!), and split missing-parent publication MUST fail!
        let missing_upper = dir.path().join("MissingSub");
        let missing_lower = dir.path().join("missingsub");
        assert!(
            !dirs_match_platform(&missing_upper, &missing_lower),
            "missing directory suffixes differing in ASCII case MUST NOT match"
        );
        assert!(dirs_match_platform(&missing_upper, &missing_upper));

        let err_split_missing = persist_summary_and_audit_bundle_atomic(
            &missing_upper,
            &missing_upper.join("conn-001.summary.receipt.json"),
            &missing_lower.join("conn-001.audit.enc"),
            &missing_upper.join("conn-001.audit.key"),
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("split bundle across case-differing missing dirs MUST fail");
        assert!(format!("{err_split_missing:#}").contains("same parent directory"));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        // 2. Distinct existing directories NEVER match.
        let sub_a = dir.path().join("sub_a");
        let sub_b = dir.path().join("sub_b");
        fs::create_dir(&sub_a).unwrap();
        fs::create_dir(&sub_b).unwrap();
        assert!(!dirs_match_platform(&sub_a, &sub_b));

        // 3. On Unix, symlink alias to the SAME existing directory matches by (dev, ino), and
        //    preserves exact-match semantics on unresolved missing suffixes.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;

            let alias_a = dir.path().join("alias_a");
            std::os::unix::fs::symlink(&sub_a, &alias_a).unwrap();
            assert!(dirs_match_platform(&sub_a, &alias_a));
            assert!(dirs_match_platform(&sub_a.join("newdir"), &alias_a.join("newdir")));
            assert!(!dirs_match_platform(&sub_a.join("NewDir"), &alias_a.join("newdir")));

            // Probe actual volume case-sensitivity cleanly so this test passes on BOTH
            // case-sensitive and case-insensitive APFS/Unix filesystems!
            let case_upper = dir.path().join("CaseProbe");
            let case_lower = dir.path().join("caseprobe");
            fs::create_dir(&case_upper).unwrap();
            match fs::create_dir(&case_lower) {
                Ok(()) => {
                    // Case-sensitive volume: distinct inodes MUST NOT match!
                    let mu = fs::metadata(&case_upper).unwrap();
                    let ml = fs::metadata(&case_lower).unwrap();
                    assert_ne!((mu.dev(), mu.ino()), (ml.dev(), ml.ino()));
                    assert!(
                        !dirs_match_platform(&case_upper, &case_lower),
                        "distinct existing dirs differing only in case MUST NOT match on case-sensitive volume"
                    );
                    let err_case_split = persist_summary_and_audit_bundle_atomic(
                        &case_upper,
                        &case_upper.join("conn-001.summary.receipt.json"),
                        &case_lower.join("conn-001.audit.enc"),
                        &case_upper.join("conn-001.audit.key"),
                        b"sum",
                        b"enc",
                        valid_key,
                    )
                    .expect_err("split bundle across distinct case-differing dirs MUST fail");
                    assert!(format!("{err_case_split:#}").contains("same parent directory"));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    // Case-insensitive volume: same inode matches via (dev, ino).
                    let mu = fs::metadata(&case_upper).unwrap();
                    let ml = fs::metadata(&case_lower).unwrap();
                    assert_eq!((mu.dev(), mu.ino()), (ml.dev(), ml.ino()));
                    assert!(dirs_match_platform(&case_upper, &case_lower));
                }
                Err(err) => panic!("unexpected error probing filesystem case sensitivity: {err}"),
            }
        }
    }

    #[test]
    fn test_r9_m10_prechecks_reader_byte_limits_before_retiring_previous_generation() {
        let dir = TestTempDir::new("r9-m10-byte-limits");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");

        let v1_sum = b"{\"gen\":1,\"summary\":\"valid-v1\"}\n";
        let v1_enc = b"NLDRAUD1-m10-v1";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_sum,
            v1_enc,
            v1_key,
        )
        .expect("v1 publish must succeed");
        let (v1_gen_sum, _, _) =
            resolve_generation_bundle_paths(&summary_path, &enc_path, &key_path).unwrap();
        let v1_gen_dir = v1_gen_sum.parent().unwrap().to_path_buf();

        // 1. Oversized audit key (> MAX_AUDIT_KEY_FILE_BYTES) MUST fail BEFORE staging or retiring v1!
        let oversized_key = vec![b'a'; MAX_AUDIT_KEY_FILE_BYTES + 1];
        let err_key = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            b"v2-sum",
            b"v2-enc",
            &oversized_key,
        )
        .expect_err("oversized audit_key_bytes MUST be rejected before publication");
        assert!(format!("{err_key:#}").contains("exceeds maximum allowed"));
        assert!(v1_gen_dir.is_dir(), "previous v1 generation MUST survive oversized replacement");
        let still_v1 = read_verified_generation_bundle(&summary_path, &enc_path, &key_path).unwrap();
        assert_eq!(still_v1.summary_bytes, v1_sum);
        assert_eq!(still_v1.enc_bytes, v1_enc);
        assert_eq!(still_v1.key_bytes.as_slice(), v1_key);

        // 2. Oversized summary (> MAX_GEN_SUMMARY_FILE_BYTES) and oversized ciphertext
        //    (> MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES) fail BEFORE creating any files on a fresh dir!
        let fresh = TestTempDir::new("r9-m10-fresh-oversized");
        let f_sum = fresh.path().join("conn-002.summary.receipt.json");
        let f_enc = fresh.path().join("conn-002.audit.enc");
        let f_key = fresh.path().join("conn-002.audit.key");
        {
            let oversized_sum = vec![b' '; MAX_GEN_SUMMARY_FILE_BYTES + 1];
            let err_sum = persist_summary_and_audit_bundle_atomic(
                fresh.path(),
                &f_sum,
                &f_enc,
                &f_key,
                &oversized_sum,
                v1_enc,
                v1_key,
            )
            .expect_err("oversized summary_json MUST be rejected before publication");
            assert!(format!("{err_sum:#}").contains("exceeds maximum allowed"));
        }
        {
            let oversized_enc = vec![0u8; MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES + 1];
            let err_enc = persist_summary_and_audit_bundle_atomic(
                fresh.path(),
                &f_sum,
                &f_enc,
                &f_key,
                v1_sum,
                &oversized_enc,
                v1_key,
            )
            .expect_err("oversized encrypted_audit_bytes MUST be rejected before publication");
            assert!(format!("{err_enc:#}").contains("exceeds maximum allowed"));
        }
        assert_eq!(
            fs::read_dir(fresh.path()).unwrap().count(),
            0,
            "oversized pre-checks must reject before creating any lockfile, manifest, or gen dir"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_r9_l1_rejects_non_utf8_basenames_before_publication() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;

        let dir = TestTempDir::new("r9-l1-non-utf8-basenames");
        let valid_sum = dir.path().join("conn-001.summary.receipt.json");
        let valid_enc = dir.path().join("conn-001.audit.enc");
        let valid_key_path = dir.path().join("conn-001.audit.key");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        let bad_sum = dir.path().join(OsStr::from_bytes(b"bad-\xff.summary.receipt.json"));
        let bad_enc = dir.path().join(OsStr::from_bytes(b"bad-\xff.audit.enc"));
        let bad_key = dir.path().join(OsStr::from_bytes(b"bad-\xff.audit.key"));

        for (s, e, k, label) in [
            (&bad_sum, &valid_enc, &valid_key_path, "non-UTF-8 summary_path"),
            (&valid_sum, &bad_enc, &valid_key_path, "non-UTF-8 enc_path"),
            (&valid_sum, &valid_enc, &bad_key, "non-UTF-8 key_path"),
        ] {
            let err = persist_summary_and_audit_bundle_atomic(
                dir.path(),
                s,
                e,
                k,
                b"sum",
                b"enc",
                valid_key,
            )
            .expect_err(&format!("{label} MUST be rejected before publication"));
            assert!(
                format!("{err:#}").contains("valid UTF-8 file name"),
                "unexpected error for {label}: {err:#}"
            );
        }

        assert_eq!(
            fs::read_dir(dir.path()).unwrap().count(),
            0,
            "non-UTF-8 basename rejection must occur before creating any files or sidecars"
        );
    }

    #[test]
    fn test_r9_l2_shared_turn_leaf_validation_between_encrypt_and_decrypt() {
        let key = generate_audit_key().unwrap();

        // 1. Exact boundary lengths (`MAX_CANONICAL_MODEL_FIELD_LEN` = 256,
        //    `MAX_REASONING_EFFORT_FIELD_LEN` = 64) round-trip cleanly through encrypt + decrypt!
        let mut exact_entry = make_turn_entry(1, b"req", b"resp");
        exact_entry.leaf.canonical_model = "m".repeat(MAX_CANONICAL_MODEL_FIELD_LEN);
        exact_entry.leaf.reasoning_effort = "e".repeat(MAX_REASONING_EFFORT_FIELD_LEN);
        let exact_arch = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![exact_entry.clone()],
        };
        let ct_exact = encrypt_audit_archive(&exact_arch, &key)
            .expect("exact-limit model and effort MUST encrypt cleanly");
        let dec_exact = decrypt_audit_archive(&ct_exact, &key)
            .expect("exact-limit model and effort MUST decrypt cleanly");
        assert_eq!(dec_exact, exact_arch);

        // 2. Oversized `canonical_model` (257 B) and `reasoning_effort` (65 B) MUST be rejected on
        //    BOTH encryption AND deserialization!
        let mut bad_model = make_turn_entry(1, b"req", b"resp");
        bad_model.leaf.canonical_model = "m".repeat(MAX_CANONICAL_MODEL_FIELD_LEN + 1);
        let arch_bad_model = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![bad_model.clone()],
        };
        assert!(
            encrypt_audit_archive(&arch_bad_model, &key).is_err(),
            "257-byte canonical_model MUST be rejected by encrypt_audit_archive"
        );
        assert!(
            serde_json::from_slice::<TurnLeafRecord>(&serde_json::to_vec(&bad_model.leaf).unwrap())
                .is_err()
        );

        let mut bad_effort = make_turn_entry(1, b"req", b"resp");
        bad_effort.leaf.reasoning_effort = "e".repeat(MAX_REASONING_EFFORT_FIELD_LEN + 1);
        let arch_bad_effort = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![bad_effort.clone()],
        };
        assert!(
            encrypt_audit_archive(&arch_bad_effort, &key).is_err(),
            "65-byte reasoning_effort MUST be rejected by encrypt_audit_archive"
        );
        assert!(
            serde_json::from_slice::<TurnLeafRecord>(&serde_json::to_vec(&bad_effort.leaf).unwrap())
                .is_err()
        );

        // 3. Invalid SHA-384 hex digests (short, uppercase, or >128 B) in ANY of the three leaf
        //    digest fields MUST be rejected by BOTH `encrypt_audit_archive` AND `decrypt_audit_archive`!
        let make_encrypted_raw = |arch: &LocalAuditArchive| -> Vec<u8> {
            let json = serde_json::to_vec(arch).unwrap();
            let comp = zstd::encode_all(json.as_slice(), 1).unwrap();
            let nonce = [0x55u8; AES_GCM_NONCE_LEN];
            let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()));
            let ct = cipher
                .encrypt(
                    Nonce::from_slice(&nonce),
                    Payload {
                        msg: comp.as_slice(),
                        aad: AUDIT_ENC_AAD,
                    },
                )
                .unwrap();
            let mut out = Vec::with_capacity(AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + ct.len());
            out.extend_from_slice(AUDIT_ENC_MAGIC);
            out.extend_from_slice(&nonce);
            out.extend_from_slice(&ct);
            out
        };

        for (mutator_name, mutate) in [
            (
                "short request_body_sha384",
                (|e: &mut LocalAuditTurnEntry| e.leaf.request_body_sha384 = "abcd".to_string())
                    as fn(&mut LocalAuditTurnEntry),
            ),
            (
                "uppercase response_body_sha384",
                (|e: &mut LocalAuditTurnEntry| {
                    e.leaf.response_body_sha384 = e.leaf.response_body_sha384.to_ascii_uppercase();
                }) as fn(&mut LocalAuditTurnEntry),
            ),
            (
                "oversized tool_calls_digest_sha384",
                (|e: &mut LocalAuditTurnEntry| {
                    e.leaf.tool_calls_digest_sha384 = "0".repeat(MAX_HEX_DIGEST_FIELD_LEN + 1);
                }) as fn(&mut LocalAuditTurnEntry),
            ),
        ] {
            let mut bad_entry = make_turn_entry(1, b"req", b"resp");
            mutate(&mut bad_entry);
            let bad_arch = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.openai.com".to_string(),
                conn_id: 1,
                turns: vec![bad_entry],
            };
            assert!(
                encrypt_audit_archive(&bad_arch, &key).is_err(),
                "encrypt_audit_archive MUST reject {mutator_name}"
            );
            let raw_ct = make_encrypted_raw(&bad_arch);
            assert!(
                decrypt_audit_archive(&raw_ct, &key).is_err(),
                "decrypt_audit_archive MUST reject {mutator_name}"
            );
        }
    }

    #[test]
    fn test_r9_l3_is_valid_gen_dir_name_requires_canonical_decimal_pid() {
        let valid_nonce = "0123456789abcdef0123456789abcdef";
        for good_pid in ["0", "1", "42", "12345", "4294967295"] {
            let name = format!(".conn-001.gen-{good_pid}-{valid_nonce}");
            assert!(
                is_valid_gen_dir_name(&name, "conn-001"),
                "canonical decimal PID {good_pid:?} must be accepted"
            );
        }
        for bad_pid in ["00", "01", "00123", "042", "00000001", "+42", "4294967296"] {
            let name = format!(".conn-001.gen-{bad_pid}-{valid_nonce}");
            assert!(
                !is_valid_gen_dir_name(&name, "conn-001"),
                "non-canonical PID {bad_pid:?} MUST be rejected"
            );
        }
    }

    #[test]
    fn test_r10_m3_shared_4mib_summary_receipt_limit() {
        assert_eq!(MAX_SUMMARY_RECEIPT_FILE_BYTES, 4 * 1024 * 1024);
        assert_eq!(MAX_GEN_SUMMARY_FILE_BYTES, MAX_SUMMARY_RECEIPT_FILE_BYTES);

        let dir = TestTempDir::new("r10-m3-shared-4mib-limit");
        let summary_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");
        let v1_sum = b"{\"gen\":1}\n";
        let v1_enc = b"NLDRAUD1-r10-m3-v1";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            v1_sum,
            v1_enc,
            v1_key,
        )
        .expect("v1 publish must succeed");

        // 1. Summary receipt of 4 MiB + 1 byte MUST be rejected by publisher BEFORE retiring v1.
        let oversized_sum = vec![b' '; MAX_SUMMARY_RECEIPT_FILE_BYTES + 1];
        let err_pub = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            &oversized_sum,
            v1_enc,
            v1_key,
        )
        .expect_err("summary > 4 MiB MUST be rejected before publication");
        assert!(format!("{err_pub:#}").contains("exceeds maximum allowed"));
        let (_, still_v1) = read_verified_summary_receipt(&summary_path).unwrap();
        assert_eq!(still_v1, v1_sum);

        // 2. Exact 4 MiB summary publishes and reads cleanly through BOTH verified readers.
        let exact_sum = vec![b' '; MAX_SUMMARY_RECEIPT_FILE_BYTES];
        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &summary_path,
            &enc_path,
            &key_path,
            &exact_sum,
            v1_enc,
            v1_key,
        )
        .expect("exact 4 MiB summary must publish cleanly");
        let (_, read_sum) = read_verified_summary_receipt(&summary_path).unwrap();
        assert_eq!(read_sum.len(), MAX_SUMMARY_RECEIPT_FILE_BYTES);
        let read_bundle = read_verified_generation_bundle(&summary_path, &enc_path, &key_path)
            .expect("exact 4 MiB summary must read cleanly via bundle reader");
        assert_eq!(read_bundle.summary_bytes.len(), MAX_SUMMARY_RECEIPT_FILE_BYTES);

        // 3. Standalone direct summary file of 4 MiB + 1 byte is rejected by BOTH readers.
        let standalone_dir = TestTempDir::new("r10-m3-standalone-oversized");
        let s_sum = standalone_dir.path().join("standalone.summary.receipt.json");
        let s_enc = standalone_dir.path().join("standalone.audit.enc");
        let s_key = standalone_dir.path().join("standalone.audit.key");
        write_private_file_atomic(&s_sum, &oversized_sum).unwrap();
        write_private_file_atomic(&s_enc, v1_enc).unwrap();
        write_private_file_atomic(&s_key, v1_key).unwrap();
        assert!(
            read_verified_summary_receipt(&s_sum).is_err(),
            "read_verified_summary_receipt MUST enforce 4 MiB cap"
        );
        assert!(
            read_verified_generation_bundle(&s_sum, &s_enc, &s_key).is_err(),
            "read_verified_generation_bundle MUST enforce 4 MiB cap"
        );
    }

    #[test]
    fn test_r10_m4_publisher_propagates_manifest_read_and_parse_errors() {
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        // 1. Corrupt JSON manifest MUST fail closed instead of being treated as None and overwritten.
        let dir1 = TestTempDir::new("r10-m4-corrupt-manifest");
        let sum1 = dir1.path().join("run.json");
        let enc1 = dir1.path().join("run.audit.enc");
        let key1 = dir1.path().join("run.audit.key");
        let (manifest1, _) = generation_manifest_and_lock_paths(&sum1).unwrap();
        let corrupt_bytes = b"{not-valid-manifest-json";
        write_private_file_atomic(&manifest1, corrupt_bytes).unwrap();

        let err_parse = persist_summary_and_audit_bundle_atomic(
            dir1.path(),
            &sum1,
            &enc1,
            &key1,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("corrupt existing manifest JSON MUST propagate error instead of overwriting");
        assert!(
            format!("{err_parse:#}").contains("parse existing bundle generation manifest"),
            "unexpected parse error: {err_parse:#}"
        );
        assert_eq!(
            fs::read(&manifest1).unwrap(),
            corrupt_bytes,
            "corrupt manifest must remain untouched on disk"
        );
        assert!(!sum1.exists());
        assert!(!enc1.exists());
        assert!(!key1.exists());

        // 2. Oversized existing manifest (> MAX_BUNDLE_GEN_MANIFEST_BYTES) MUST propagate read error.
        let dir2 = TestTempDir::new("r10-m4-oversized-manifest");
        let sum2 = dir2.path().join("run.json");
        let enc2 = dir2.path().join("run.audit.enc");
        let key2 = dir2.path().join("run.audit.key");
        let (manifest2, _) = generation_manifest_and_lock_paths(&sum2).unwrap();
        let oversized = vec![b' '; MAX_BUNDLE_GEN_MANIFEST_BYTES + 1];
        write_private_file_atomic(&manifest2, &oversized).unwrap();

        let err_size = persist_summary_and_audit_bundle_atomic(
            dir2.path(),
            &sum2,
            &enc2,
            &key2,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("oversized existing manifest MUST propagate read error instead of overwriting");
        assert!(
            format!("{err_size:#}").contains("read existing bundle generation manifest"),
            "unexpected oversized-manifest error: {err_size:#}"
        );
        assert_eq!(fs::read(&manifest2).unwrap().len(), oversized.len());
        assert!(!sum2.exists());

        // 3. On Unix (non-root), an unreadable 0o000 manifest MUST propagate PermissionDenied.
        #[cfg(unix)]
        if unsafe { libc::geteuid() } != 0 {
            use std::os::unix::fs::PermissionsExt as _;

            let dir3 = TestTempDir::new("r10-m4-unreadable-manifest");
            let sum3 = dir3.path().join("run.json");
            let enc3 = dir3.path().join("run.audit.enc");
            let key3 = dir3.path().join("run.audit.key");
            let (manifest3, _) = generation_manifest_and_lock_paths(&sum3).unwrap();
            let owner_manifest = br#"{"version":1,"generation_dir":".run.gen-1-00000000000000000000000000000000","summary_sha384":"","enc_sha384":"","key_sha384":"","summary_file_name":"run.summary.receipt.json"}"#;
            write_private_file_atomic(&manifest3, owner_manifest).unwrap();
            fs::set_permissions(&manifest3, fs::Permissions::from_mode(0o000)).unwrap();

            let err_perm = persist_summary_and_audit_bundle_atomic(
                dir3.path(),
                &sum3,
                &enc3,
                &key3,
                b"sum",
                b"enc",
                valid_key,
            )
            .expect_err("unreadable existing manifest MUST fail closed instead of overwriting");
            fs::set_permissions(&manifest3, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(
                format!("{err_perm:#}").contains("read existing bundle generation manifest"),
                "unexpected unreadable-manifest error: {err_perm:#}"
            );
            assert_eq!(
                fs::read(&manifest3).unwrap(),
                owner_manifest,
                "unreadable manifest owned by another summary MUST remain intact"
            );
            assert!(!sum3.exists());
        }
    }

    #[test]
    fn test_r10_m5_paths_refer_to_same_target_compares_parent_dev_ino() {
        let dir = TestTempDir::new("r10-m5-parent-dev-ino");
        let dir_a = dir.path().join("dir_a");
        let dir_b = dir.path().join("dir_b");
        fs::create_dir(&dir_a).unwrap();
        fs::create_dir(&dir_b).unwrap();

        assert!(
            !paths_refer_to_same_target(&dir_a.join("audit.enc"), &dir_b.join("audit.enc"))
                .unwrap()
        );

        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::fs::MetadataExt as _;

            // Simulate two distinct mount/alias paths pointing at the exact same parent directory
            // `(dev, ino)` (as occurs with Linux bind mounts where `fs::canonicalize` keeps
            // distinct mount-path prefixes): `alias_a != dir_a`, yet `fs::metadata` matches `(dev, ino)`.
            let alias_a = dir.path().join("bind_alias_a");
            std::os::unix::fs::symlink(&dir_a, &alias_a).unwrap();
            assert_ne!(alias_a, dir_a);
            let ma = fs::metadata(&alias_a).unwrap();
            let mr = fs::metadata(&dir_a).unwrap();
            assert_eq!((ma.dev(), ma.ino()), (mr.dev(), mr.ino()));

            assert!(
                parent_dirs_match_for_alias(&alias_a, &dir_a),
                "distinct paths with identical parent (dev, ino) MUST match"
            );
            assert!(
                same_target_with_parents(
                    &alias_a,
                    Some(OsStr::new("audit.enc")),
                    &dir_a,
                    Some(OsStr::new("audit.enc")),
                ),
                "absent files with same basename under same parent (dev, ino) MUST collide"
            );
            assert!(
                same_target_with_parents(
                    &alias_a.join("missing_sub"),
                    Some(OsStr::new("audit.enc")),
                    &dir_a.join("missing_sub"),
                    Some(OsStr::new("audit.enc")),
                ),
                "absent files under missing child of same ancestor (dev, ino) MUST collide"
            );
            assert!(
                !same_target_with_parents(
                    &alias_a,
                    Some(OsStr::new("audit.enc")),
                    &dir_a,
                    Some(OsStr::new("audit.key")),
                ),
                "distinct basenames under same parent (dev, ino) must remain distinct"
            );
            assert!(
                !same_target_with_parents(
                    &dir_b,
                    Some(OsStr::new("audit.enc")),
                    &dir_a,
                    Some(OsStr::new("audit.enc")),
                ),
                "same basename under distinct parent (dev, ino) must remain distinct"
            );
            assert!(
                paths_refer_to_same_target(&alias_a.join("absent.enc"), &dir_a.join("absent.enc"))
                    .unwrap()
            );

            // Probe case-sensitivity of the underlying filesystem: distinct existing parent
            // directories differing only in ASCII case MUST NOT alias on case-sensitive volumes.
            let upper_dir = dir.path().join("ParentCase");
            let lower_dir = dir.path().join("parentcase");
            fs::create_dir(&upper_dir).unwrap();
            match fs::create_dir(&lower_dir) {
                Ok(()) => {
                    assert!(
                        !parent_dirs_match_for_alias(&upper_dir, &lower_dir),
                        "distinct existing parent inodes differing in case MUST NOT match"
                    );
                    assert!(
                        !paths_refer_to_same_target(
                            &upper_dir.join("absent.enc"),
                            &lower_dir.join("absent.enc"),
                        )
                        .unwrap()
                    );
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    assert!(parent_dirs_match_for_alias(&upper_dir, &lower_dir));
                    assert!(
                        paths_refer_to_same_target(
                            &upper_dir.join("absent.enc"),
                            &lower_dir.join("absent.enc"),
                        )
                        .unwrap()
                    );
                }
                Err(err) => panic!("unexpected error probing filesystem case sensitivity: {err}"),
            }
        }
    }

    #[test]
    fn test_r10_m6_case_insensitive_suffix_and_actual_basename_sidecar_resolution() {
        // 1. Portable unit tests for ASCII case-insensitive suffix stripping (including UTF-8 prefixes).
        assert_eq!(
            strip_suffix_ascii_case_insensitive("run.JSON", ".json"),
            Some("run")
        );
        assert_eq!(
            strip_suffix_ascii_case_insensitive(
                "run.SUMMARY.RECEIPT.JSON",
                ".summary.receipt.json"
            ),
            Some("run")
        );
        assert_eq!(
            strip_suffix_ascii_case_insensitive("café.JsOn", ".json"),
            Some("café")
        );
        assert_eq!(
            strip_suffix_ascii_case_insensitive("run.txt", ".json"),
            None
        );

        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let dir = TestTempDir::new("r10-m6-ci-sidecars");
            // Probe whether the test volume is case-insensitive.
            let probe_lower = dir.path().join("ci_probe.txt");
            let probe_upper = dir.path().join("CI_PROBE.TXT");
            fs::write(&probe_lower, b"probe").unwrap();
            let is_case_insensitive = probe_upper.exists();
            let _ = fs::remove_file(&probe_lower);
            assert_eq!(
                !dir_is_case_sensitive(dir.path()),
                is_case_insensitive,
                "dir_is_case_sensitive must match actual filesystem case-sensitivity"
            );

            if is_case_insensitive {
                // Case-insensitive suffix stripping works even before any file exists on disk.
                assert_eq!(
                    bundle_manifest_stem(&dir.path().join("sample.JSON")).unwrap(),
                    "sample"
                );
                assert_eq!(
                    bundle_manifest_stem(&dir.path().join("sample.SUMMARY.RECEIPT.JSON")).unwrap(),
                    "sample"
                );
                let sum_canon = dir.path().join("MyRun.json");
                let sum_alias = dir.path().join("myrun.JSON");
                let enc_path = dir.path().join("MyRun.audit.enc");
                let key_path = dir.path().join("MyRun.audit.key");
                let v1_sum = b"{\"gen\":1,\"stale_compat\":true}\n";
                let v1_enc = b"NLDRAUD1-m6-v1";
                let v1_key =
                    b"1111111111111111111111111111111111111111111111111111111111111111\n";
                let v2_sum = b"{\"gen\":2,\"fresh_manifest\":true}\n";
                let v2_enc = b"NLDRAUD1-m6-v2";
                let v2_key =
                    b"2222222222222222222222222222222222222222222222222222222222222222\n";

                persist_summary_and_audit_bundle_atomic(
                    dir.path(),
                    &sum_canon,
                    &enc_path,
                    &key_path,
                    v1_sum,
                    v1_enc,
                    v1_key,
                )
                .expect("v1 publish must succeed");
                // Interrupt v2 after manifest rename so top-level `MyRun.json` stays on stale v1
                // while `.MyRun.gen.json` points to v2!
                assert!(
                    persist_summary_and_audit_bundle_atomic_inner(
                        dir.path(),
                        &sum_canon,
                        &enc_path,
                        &key_path,
                        v2_sum,
                        v2_enc,
                        v2_key,
                        GenerationFault::FailManifestPostRenameSync,
                    )
                    .is_err()
                );
                assert_eq!(fs::read(&sum_canon).unwrap(), v1_sum);

                // Passing `myrun.JSON` MUST derive the EXACT same `.MyRun.gen.json`/`.MyRun.gen.lock`
                // sidecars and return v2 from BOTH verified readers (never stale compatibility v1)!
                assert_eq!(
                    generation_manifest_and_lock_paths(&sum_alias),
                    generation_manifest_and_lock_paths(&sum_canon),
                    "case-aliased summary path MUST resolve to exact same sidecar paths"
                );
                let (resolved_sum_path, sum_bytes) = read_verified_summary_receipt(&sum_alias)
                    .expect("case-aliased summary reader must resolve v2 generation");
                assert_ne!(resolved_sum_path, sum_alias);
                assert_eq!(sum_bytes, v2_sum);

                let bundle = read_verified_generation_bundle(&sum_alias, &enc_path, &key_path)
                    .expect("case-aliased bundle reader must resolve v2 generation");
                assert_eq!(bundle.summary_bytes, v2_sum);
                assert_eq!(bundle.enc_bytes, v2_enc);
                assert_eq!(bundle.key_bytes.as_slice(), v2_key);

                // Even if the top-level compatibility `MyRun.json` is absent (interrupted first
                // publish), `myrun.JSON` STILL resolves `.MyRun.gen.json` and returns v2!
                fs::remove_file(&sum_canon).unwrap();
                let (_, sum_bytes_no_compat) = read_verified_summary_receipt(&sum_alias)
                    .expect("case-aliased reader must resolve manifest even without compat file");
                assert_eq!(sum_bytes_no_compat, v2_sum);

                // Also verify `.summary.receipt.json` vs `.SUMMARY.RECEIPT.JSON` aliasing.
                let full_canon = dir.path().join("ConnSeven.summary.receipt.json");
                let full_alias = dir.path().join("connseven.SUMMARY.RECEIPT.JSON");
                let full_enc = dir.path().join("ConnSeven.audit.enc");
                let full_key = dir.path().join("ConnSeven.audit.key");
                persist_summary_and_audit_bundle_atomic(
                    dir.path(),
                    &full_canon,
                    &full_enc,
                    &full_key,
                    v1_sum,
                    v1_enc,
                    v1_key,
                )
                .unwrap();
                assert!(
                    persist_summary_and_audit_bundle_atomic_inner(
                        dir.path(),
                        &full_canon,
                        &full_enc,
                        &full_key,
                        v2_sum,
                        v2_enc,
                        v2_key,
                        GenerationFault::FailManifestPostRenameSync,
                    )
                    .is_err()
                );
                assert_eq!(
                    generation_manifest_and_lock_paths(&full_alias),
                    generation_manifest_and_lock_paths(&full_canon)
                );
                let (_, full_v2) = read_verified_summary_receipt(&full_alias).unwrap();
                assert_eq!(full_v2, v2_sum);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r10_m7_acquire_bundle_flock_rejects_hard_linked_lock_without_fchmod() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = TestTempDir::new("r10-m7-hardlink-lock");
        let sum_path = dir.path().join("conn-001.summary.receipt.json");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");
        let (_, lock_path) = generation_manifest_and_lock_paths(&sum_path).unwrap();
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        // 1. Hard-link a same-owner `0o644` file at `.conn-001.gen.lock`: bundle publisher MUST
        //    reject `nlink() != 1` BEFORE `fchmod(0o600)` or `flock`, leaving victim mode `0o644`!
        let victim = dir.path().join("unrelated-victim.txt");
        fs::write(&victim, b"unrelated-public-data").unwrap();
        fs::set_permissions(&victim, fs::Permissions::from_mode(0o644)).unwrap();
        fs::hard_link(&victim, &lock_path).unwrap();

        let err_pub = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_path,
            &enc_path,
            &key_path,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("hard-linked bundle lockfile MUST be rejected");
        assert!(
            format!("{err_pub:#}").contains("hard-link count 2"),
            "unexpected hard-linked bundle lock error: {err_pub:#}"
        );
        assert_eq!(
            fs::metadata(&victim).unwrap().permissions().mode() & 0o777,
            0o644,
            "unrelated hard-linked victim file permissions MUST NOT be mutated to 0o600"
        );

        let err_shared = acquire_bundle_flock_shared(&lock_path, false)
            .expect_err("shared bundle lock MUST also reject hard-linked lock inode");
        assert!(format!("{err_shared:#}").contains("hard-link count 2"));
        assert_eq!(
            fs::metadata(&victim).unwrap().permissions().mode() & 0o777,
            0o644
        );

        // 2. Standalone `write_encrypted_audit_files` MUST also reject hard-linked `.{enc}.lock`
        //    without mutating the unrelated victim's permissions!
        let standalone_enc = dir.path().join("standalone.audit.enc");
        let standalone_key = dir.path().join("standalone.audit.key");
        let standalone_lock = standalone_audit_lock_path(&standalone_enc).unwrap();
        let victim2 = dir.path().join("unrelated-victim-2.txt");
        fs::write(&victim2, b"unrelated-2").unwrap();
        fs::set_permissions(&victim2, fs::Permissions::from_mode(0o644)).unwrap();
        fs::hard_link(&victim2, &standalone_lock).unwrap();

        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 10,
            turns: vec![make_turn_entry(1, b"req", b"resp")],
        };
        let err_standalone = write_encrypted_audit_files(&archive, &standalone_enc, &standalone_key)
            .expect_err("hard-linked standalone audit lockfile MUST be rejected");
        assert!(format!("{err_standalone:#}").contains("hard-link count 2"));
        assert_eq!(
            fs::metadata(&victim2).unwrap().permissions().mode() & 0o777,
            0o644,
            "standalone writer MUST NOT mutate permissions of hard-linked file"
        );
    }

    #[test]
    fn test_r10_m8_direct_bundle_read_acquires_standalone_audit_writer_lock() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let decode_key_bytes = |raw: &[u8]| -> [u8; 32] {
            let trimmed = std::str::from_utf8(raw).unwrap().trim();
            let mut key = [0u8; 32];
            hex::decode_to_slice(trimmed, &mut key).unwrap();
            key
        };

        // 1. First-publication standalone race: `enc_path` and `key_path` exist without any
        //    `.{enc_name}.lock` yet; a concurrent `write_encrypted_audit_files` rotates BOTH files
        //    right AFTER reader reads v1 `enc_path` and BEFORE reader reads `key_path`. Direct
        //    reader MUST detect `.{enc_name}.lock` appeared mid-read, retry under shared lock, and
        //    return consistent v2 `(enc, key)` that decrypts cleanly!
        let dir = TestTempDir::new("r10-m8-standalone-race");
        let sum_path = dir.path().join("standalone.summary.receipt.json");
        let enc_path = dir.path().join("standalone.audit.enc");
        let key_path = dir.path().join("standalone.audit.key");
        let standalone_lock = standalone_audit_lock_path(&enc_path).unwrap();

        let arch_v1 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![make_turn_entry(1, b"v1-req", b"v1-resp")],
        };
        let arch_v2 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 2,
            turns: vec![make_turn_entry(1, b"v2-req", b"v2-resp")],
        };

        let v1_key = generate_audit_key().unwrap();
        let v1_ct = encrypt_audit_archive(&arch_v1, &v1_key).unwrap();
        let v1_key_hex = format!("{}\n", hex::encode(v1_key.as_slice()));
        write_private_file_atomic(&sum_path, b"{\"standalone\":true}\n").unwrap();
        write_private_file_atomic(&enc_path, &v1_ct).unwrap();
        write_private_file_atomic(&key_path, v1_key_hex.as_bytes()).unwrap();
        assert!(!standalone_lock.exists());

        let e_hook = enc_path.clone();
        let k_hook = key_path.clone();
        let arch_v2_hook = arch_v2.clone();
        let bundle = read_verified_generation_bundle_with_hooks(
            &sum_path,
            &enc_path,
            &key_path,
            None,
            Some(Box::new(move || {
                write_encrypted_audit_files(&arch_v2_hook, &e_hook, &k_hook)
                    .expect("concurrent standalone write_encrypted_audit_files must succeed");
            })),
        )
        .expect("direct bundle read must recover from first-publication standalone race");
        assert!(standalone_lock.is_file());
        let decrypted = decrypt_audit_archive(
            &bundle.enc_bytes,
            &decode_key_bytes(bundle.key_bytes.as_slice()),
        )
        .expect("retried direct bundle read MUST return consistent (enc, key) pair");
        assert_eq!(decrypted, arch_v2);

        // 2. Holding shared lock on `.{enc_name}.lock` blocks concurrent `write_encrypted_audit_files`
        //    until dropped.
        let shared_guard = acquire_bundle_flock_shared(&standalone_lock, false)
            .expect("acquire standalone shared lock")
            .expect("standalone lock exists");
        let writer_done = Arc::new(AtomicBool::new(false));
        let writer_done_bg = Arc::clone(&writer_done);
        let e_bg = enc_path.clone();
        let k_bg = key_path.clone();
        let arch_v3 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 3,
            turns: vec![make_turn_entry(1, b"v3-req", b"v3-resp")],
        };
        let writer = std::thread::spawn(move || {
            write_encrypted_audit_files(&arch_v3, &e_bg, &k_bg).unwrap();
            writer_done_bg.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(
            !writer_done.load(Ordering::SeqCst),
            "write_encrypted_audit_files MUST block while direct reader holds shared standalone lock"
        );
        drop(shared_guard);
        writer.join().expect("writer thread panicked");
        assert!(writer_done.load(Ordering::SeqCst));

        // 3. Multi-threaded stress test: repeated standalone rotations vs concurrent direct bundle
        //    readers MUST NEVER observe torn `(enc, key)` decryption failures!
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..2 {
            let stop_r = Arc::clone(&stop);
            let rs = sum_path.clone();
            let re = enc_path.clone();
            let rk = key_path.clone();
            readers.push(std::thread::spawn(move || {
                let mut reads = 0usize;
                while !stop_r.load(Ordering::Relaxed) || reads < 5 {
                    let b = read_verified_generation_bundle(&rs, &re, &rk)
                        .expect("direct reader under standalone lock must not fail");
                    let k = decode_key_bytes(b.key_bytes.as_slice());
                    let dec = decrypt_audit_archive(&b.enc_bytes, &k)
                        .expect("direct reader must never observe torn standalone (enc, key)");
                    assert_eq!(dec.turns.len(), 1);
                    reads += 1;
                }
            }));
        }
        for gen_idx in 10u64..25u64 {
            let arch = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.openai.com".to_string(),
                conn_id: gen_idx,
                turns: vec![make_turn_entry(
                    1,
                    format!("req-{gen_idx}").as_bytes(),
                    format!("resp-{gen_idx}").as_bytes(),
                )],
            };
            write_encrypted_audit_files(&arch, &enc_path, &key_path).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().expect("reader thread panicked");
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r10_m9_write_encrypted_audit_files_durably_creates_distinct_key_parent() {
        use std::os::unix::fs::PermissionsExt as _;
        use std::sync::atomic::Ordering;

        struct HookResetGuard;
        impl Drop for HookResetGuard {
            fn drop(&mut self) {
                TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
                    let mut h = hook.borrow_mut();
                    h.fail_on_path = None;
                    h.synced_paths.clear();
                });
            }
        }
        let _reset_guard = HookResetGuard;

        let root_dir = TestTempDir::new("r10-m9-distinct-key-parent");
        let canon_root = fs::canonicalize(root_dir.path()).unwrap();
        let enc_dir = root_dir.path().join("enc-dir");
        let key_parent_top = root_dir.path().join("keys-top");
        let key_dir = key_parent_top.join("nested-key-dir");
        let enc_path = enc_dir.join("audit.enc");
        let key_path = key_dir.join("audit.key");

        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 99,
            turns: vec![make_turn_entry(1, b"m9-req", b"m9-resp")],
        };

        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = None;
            h.synced_paths.clear();
        });
        let before_fsyncs = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        write_encrypted_audit_files(&archive, &enc_path, &key_path)
            .expect("write_encrypted_audit_files with distinct new key parent must succeed");
        let after_fsyncs = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
        assert!(
            after_fsyncs.saturating_sub(before_fsyncs) >= 3,
            "expected >= 3 containing-parent fsync barriers for enc-dir, keys-top, and nested-key-dir (got {})",
            after_fsyncs.saturating_sub(before_fsyncs)
        );
        for created in [&enc_dir, &key_parent_top, &key_dir] {
            assert_eq!(
                fs::metadata(created).unwrap().permissions().mode() & 0o777,
                0o700,
                "newly created directory {} must have strict 0o700 mode",
                created.display()
            );
        }
        let canon_enc_dir = fs::canonicalize(&enc_dir).unwrap();
        let canon_keys_top = fs::canonicalize(&key_parent_top).unwrap();
        let canon_key_dir = fs::canonicalize(&key_dir).unwrap();
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let synced = &hook.borrow().synced_paths;
            for expected in [&canon_root, &canon_enc_dir, &canon_keys_top, &canon_key_dir] {
                assert!(
                    synced.iter().any(|p| p == expected),
                    "expected durable fsync barrier on {} (synced={synced:?})",
                    expected.display()
                );
            }
        });
        let loaded_key = read_audit_key_file(&key_path).unwrap();
        let loaded_arch = decrypt_audit_archive(&fs::read(&enc_path).unwrap(), &loaded_key).unwrap();
        assert_eq!(loaded_arch, archive);

        // If containing-parent fsync fails while creating the distinct key parent, fail BEFORE
        // staging or writing `enc_path`!
        let enc2_dir = root_dir.path().join("enc2-dir");
        let keys2_top = root_dir.path().join("keys2-top");
        fs::create_dir(&keys2_top).unwrap();
        let canon_keys2_top = fs::canonicalize(&keys2_top).unwrap();
        let enc2_path = enc2_dir.join("audit.enc");
        let key2_path = keys2_top.join("fail-nested").join("audit.key");
        TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = Some(canon_keys2_top.clone());
            h.synced_paths.clear();
        });
        let err = write_encrypted_audit_files(&archive, &enc2_path, &key2_path)
            .expect_err("failed key-parent durability barrier MUST abort before staging/writing");
        assert!(format!("{err:#}").contains("injected fsync failure"));
        assert!(
            !enc2_path.exists(),
            "enc_path MUST NOT be written when key_path parent durability fails"
        );
        assert!(!key2_path.exists());
    }

    #[test]
    fn test_r10_m10_portable_std_bundle_locks_exclusive_and_shared() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let dir = TestTempDir::new("r10-m10-std-bundle-locks");
        let lock_path = dir.path().join(".bundle.gen.lock");

        // 1. `create_if_missing = false` returns Ok(None) without creating a stray lockfile.
        assert!(
            acquire_bundle_std_lock_shared(&lock_path, false)
                .unwrap()
                .is_none()
        );
        assert!(!lock_path.exists());

        // 2. Exclusive `File::lock()` creates the lockfile and blocks a concurrent shared reader
        //    until the exclusive lock guard is dropped.
        let excl = acquire_bundle_std_lock_exclusive(&lock_path).unwrap();
        assert!(lock_path.is_file());
        let shared_done = Arc::new(AtomicBool::new(false));
        let shared_done_bg = Arc::clone(&shared_done);
        let lp_bg = lock_path.clone();
        let reader = std::thread::spawn(move || {
            let _sh = acquire_bundle_std_lock_shared(&lp_bg, false)
                .expect("shared lock succeeds after exclusive drop")
                .expect("lock file exists");
            shared_done_bg.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(
            !shared_done.load(Ordering::SeqCst),
            "shared lock MUST block while exclusive lock is held"
        );
        drop(excl);
        reader.join().expect("reader thread panicked");
        assert!(shared_done.load(Ordering::SeqCst));

        // 3. Multiple concurrent shared locks succeed simultaneously while blocking an exclusive
        //    writer until ALL shared lock guards drop.
        let sh1 = acquire_bundle_std_lock_shared(&lock_path, true)
            .unwrap()
            .expect("first shared lock");
        let sh2 = acquire_bundle_std_lock_shared(&lock_path, false)
            .unwrap()
            .expect("second concurrent shared lock");
        let excl_done = Arc::new(AtomicBool::new(false));
        let excl_done_bg = Arc::clone(&excl_done);
        let lp_bg2 = lock_path.clone();
        let writer = std::thread::spawn(move || {
            let _ex = acquire_bundle_std_lock_exclusive(&lp_bg2)
                .expect("exclusive lock succeeds after all shared guards drop");
            excl_done_bg.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(
            !excl_done.load(Ordering::SeqCst),
            "exclusive lock MUST block while shared locks are held"
        );
        drop(sh1);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !excl_done.load(Ordering::SeqCst),
            "exclusive lock MUST remain blocked until the last shared lock drops"
        );
        drop(sh2);
        writer.join().expect("writer thread panicked");
        assert!(excl_done.load(Ordering::SeqCst));

        // 4. Non-regular directory (and symlink on Unix) MUST be rejected.
        let dir_lock = dir.path().join(".dir.gen.lock");
        fs::create_dir(&dir_lock).unwrap();
        assert!(acquire_bundle_std_lock_exclusive(&dir_lock).is_err());
        assert!(acquire_bundle_std_lock_shared(&dir_lock, false).is_err());

        #[cfg(unix)]
        {
            let sym_lock = dir.path().join(".sym.gen.lock");
            let target = dir.path().join("target.txt");
            fs::write(&target, b"").unwrap();
            std::os::unix::fs::symlink(&target, &sym_lock).unwrap();
            assert!(acquire_bundle_std_lock_exclusive(&sym_lock).is_err());
            assert!(acquire_bundle_std_lock_shared(&sym_lock, false).is_err());
        }
    }

    #[test]
    fn test_r10_l1_commit_opens_sync_dirs_before_creating_backup() {
        let dir = TestTempDir::new("r10-l1-open-sync-before-backup");
        let enc_path = dir.path().join("conn-001.audit.enc");
        let key_path = dir.path().join("conn-001.audit.key");
        let v1_enc = b"v1-enc-intact";
        let v1_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        write_private_file_atomic(&enc_path, v1_enc).unwrap();
        write_private_file_atomic(&key_path, v1_key).unwrap();

        let err = commit_generation_files_atomic(
            dir.path(),
            &[
                (&enc_path, b"v2-enc", "encrypted audit archive"),
                (&key_path, b"2222222222222222222222222222222222222222222222222222222222222222\n", "audit archive key"),
            ],
            GenerationFault::FailOpenSyncDir,
        )
        .expect_err("open_dir_for_sync failure MUST fail closed");
        assert!(
            format!("{err:#}").contains("injected open_dir_for_sync failure"),
            "unexpected error: {err:#}"
        );

        // ZERO `.conn-backup-*` directories or `.tmp-*` staging files may be left behind!
        let leftover: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".conn-backup-") || name.contains(".tmp-"))
            .collect();
        assert!(
            leftover.is_empty(),
            "open_dir_for_sync failure MUST NOT orphan backup directories or temp files (found {leftover:?})"
        );

        // Pre-existing files remain 100% intact.
        assert_eq!(fs::read(&enc_path).unwrap(), v1_enc);
        assert_eq!(fs::read(&key_path).unwrap(), v1_key);
    }

    #[test]
    fn test_r11_h3_m4_non_unix_unsupported_err_and_macos_acl_stripping() {
        let err = unsupported_non_unix_private_write_err(Path::new("audit.key"), "write key");
        let io_err = err
            .downcast_ref::<io::Error>()
            .expect("non-Unix rejection MUST carry downcastable io::Error");
        assert_eq!(io_err.kind(), io::ErrorKind::Unsupported);

        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd as _;

            const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
            const ACL_FIRST_ENTRY: libc::c_int = 0;
            unsafe extern "C" {
                fn acl_get_fd_np(fd: libc::c_int, acl_type: libc::c_int) -> *mut libc::c_void;
                fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
                fn acl_get_entry(
                    acl: *mut libc::c_void,
                    entry_id: libc::c_int,
                    entry_p: *mut *mut libc::c_void,
                ) -> libc::c_int;
            }
            let file_has_ext_acl = |p: &Path| -> bool {
                let f = fs::File::open(p).unwrap();
                let acl = unsafe { acl_get_fd_np(f.as_raw_fd(), ACL_TYPE_EXTENDED) };
                if acl.is_null() {
                    return false;
                }
                let mut entry: *mut libc::c_void = std::ptr::null_mut();
                let has = unsafe { acl_get_entry(acl, ACL_FIRST_ENTRY, &mut entry) } == 0;
                unsafe {
                    acl_free(acl);
                }
                has
            };

            let dir = TestTempDir::new("r11-h3-macos-acl");
            // Attach an inherited read ACL to `dir` via macOS `chmod +a` if supported on this volume.
            let acl_attach_ok = std::process::Command::new("chmod")
                .args(["+a", "everyone allow read,file_inherit,directory_inherit"])
                .arg(dir.path())
                .status()
                .is_ok_and(|s| s.success());
            if acl_attach_ok {
                // Control file created normally inherits the extended ACL, and low-level
                // `clear_and_verify_no_unsafe_acl_on_fd` still strips it cleanly.
                let plain = dir.path().join("plain-inherited.txt");
                fs::write(&plain, b"plain").unwrap();
                assert!(
                    file_has_ext_acl(&plain),
                    "control file in ACL-inheriting directory must inherit extended ACL"
                );
                {
                    let f = fs::OpenOptions::new().read(true).write(true).open(&plain).unwrap();
                    clear_and_verify_no_unsafe_acl_on_fd(f.as_raw_fd(), &plain, "plain", false)
                        .unwrap();
                }
                assert!(
                    !file_has_ext_acl(&plain),
                    "clear_and_verify_no_unsafe_acl_on_fd MUST strip inherited extended ACL"
                );

                // [R12-NS-H2] Creating private files inside an ACL-inheriting parent directory MUST
                // fail closed BEFORE creating any temporary or target file (eliminating the
                // open-before-ACL-clear window!).
                let gen_file = dir.path().join("gen-key.key");
                let err_gen = write_new_private_file_synced(
                    &gen_file,
                    b"secret-gen-key",
                    "audit archive key",
                )
                .expect_err("write_new_private_file_synced MUST reject ACL-bearing parent dir");
                assert!(format!("{err_gen:#}").contains("extended ACL"));
                assert!(!gen_file.exists());

                let staged_target = dir.path().join("staged-key.key");
                let err_staged = write_private_file_atomic(&staged_target, b"secret-staged-key")
                    .expect_err("stage_private_temp_file MUST reject ACL-bearing parent dir");
                assert!(format!("{err_staged:#}").contains("extended ACL"));
                assert!(!staged_target.exists());

                let enc_path = dir.path().join("acl-test.audit.enc");
                let key_path = dir.path().join("acl-test.audit.key");
                let archive = LocalAuditArchive {
                    version: LOCAL_AUDIT_ARCHIVE_VERSION,
                    host: "api.openai.com".to_string(),
                    conn_id: 11,
                    turns: vec![make_turn_entry(1, b"req", b"resp")],
                };
                let err_audit = write_encrypted_audit_files(&archive, &enc_path, &key_path)
                    .expect_err("write_encrypted_audit_files MUST reject ACL-bearing parent dir");
                assert!(format!("{err_audit:#}").contains("extended ACL"));
                assert!(!enc_path.exists() && !key_path.exists());

                // Once the unsafe extended ACL is cleared from the parent directory, all private
                // writers succeed and produce zero-ACL private files!
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(dir.path())
                    .status();
                write_new_private_file_synced(&gen_file, b"secret-gen-key", "audit archive key")
                    .unwrap();
                assert!(!file_has_ext_acl(&gen_file));
                write_private_file_atomic(&staged_target, b"secret-staged-key").unwrap();
                assert!(!file_has_ext_acl(&staged_target));
                write_encrypted_audit_files(&archive, &enc_path, &key_path).unwrap();
                assert!(!file_has_ext_acl(&key_path));
                assert!(!file_has_ext_acl(&enc_path));
            }
        }
    }

    #[test]
    fn test_r11_m5_case_sensitive_apfs_distinguishes_sample_json_and_uppercase_json() {
        struct CaseSensitivityResetGuard;
        impl Drop for CaseSensitivityResetGuard {
            fn drop(&mut self) {
                TEST_CASE_SENSITIVE_OVERRIDE.set(None);
            }
        }
        let _reset = CaseSensitivityResetGuard;

        let dir = TestTempDir::new("r11-m5-case-sensitive-apfs");
        // Verify real volume detection matches a live filesystem case-sensitivity probe.
        let probe_lo = dir.path().join("r11_probe.txt");
        let probe_hi = dir.path().join("R11_PROBE.TXT");
        fs::write(&probe_lo, b"p").unwrap();
        let volume_is_case_sensitive = !probe_hi.exists();
        let _ = fs::remove_file(&probe_lo);
        assert_eq!(dir_is_case_sensitive(dir.path()), volume_is_case_sensitive);

        // Simulate a case-sensitive APFS volume (`case_sensitive == true`).
        TEST_CASE_SENSITIVE_OVERRIDE.set(Some(true));

        let lower_sum = dir.path().join("sample.json");
        let upper_sum = dir.path().join("sample.JSON");
        assert_eq!(strip_summary_manifest_suffix("sample.json", true), "sample");
        assert_eq!(
            strip_summary_manifest_suffix("sample.JSON", true),
            "sample.JSON"
        );
        assert_eq!(bundle_manifest_stem(&lower_sum).unwrap(), "sample");
        assert_eq!(bundle_manifest_stem(&upper_sum).unwrap(), "sample.JSON");
        assert_ne!(
            generation_manifest_and_lock_paths(&lower_sum),
            generation_manifest_and_lock_paths(&upper_sum),
            "sample.json and sample.JSON MUST derive distinct sidecars on case-sensitive volumes"
        );
        assert!(
            !names_match_in_dir(dir.path(), "sample.json", "sample.JSON"),
            "names_match_in_dir MUST NOT fold ASCII case on case-sensitive volumes"
        );
        assert!(names_match_in_dir(dir.path(), "sample.json", "sample.json"));

        // A manifest recorded for `sample.JSON` MUST NOT match `sample.json` on a case-sensitive
        // volume, AND attempting to overwrite `.sample.gen.json` owned by `sample.JSON` (or an
        // ambiguous manifest with `summary_file_name: None`) MUST fail closed!
        let enc_path = dir.path().join("sample.audit.enc");
        let key_path = dir.path().join("sample.audit.key");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let (lower_manifest_path, _) = generation_manifest_and_lock_paths(&lower_sum).unwrap();
        let foreign_case_manifest = BundleGenerationManifest {
            version: BUNDLE_GEN_MANIFEST_VERSION,
            generation_dir: ".sample.gen-1-00000000000000000000000000000000".to_string(),
            summary_sha384: hex::encode(sha384_bytes(b"upper-receipt")),
            enc_sha384: hex::encode(sha384_bytes(b"upper-enc")),
            key_sha384: hex::encode(sha384_bytes(valid_key)),
            summary_file_name: Some("sample.JSON".to_string()),
            enc_file_name: Some("sample.audit.enc".to_string()),
            key_file_name: Some("sample.audit.key".to_string()),
        };
        assert!(
            !manifest_matches_requested_summary(&foreign_case_manifest, &lower_sum).unwrap(),
            "manifest owned by sample.JSON MUST NOT match sample.json on case-sensitive volume"
        );
        assert!(
            !manifest_matches_requested_bundle(
                &foreign_case_manifest,
                &lower_sum,
                &enc_path,
                &key_path
            )
            .unwrap()
        );
        write_private_file_atomic(
            &lower_manifest_path,
            &serde_json::to_vec_pretty(&foreign_case_manifest).unwrap(),
        )
        .unwrap();
        let err_owner = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &lower_sum,
            &enc_path,
            &key_path,
            b"lower-receipt",
            b"lower-enc",
            valid_key,
        )
        .expect_err("publisher MUST refuse to overwrite manifest owned by sample.JSON on case-sensitive volume");
        assert!(format!("{err_owner:#}").contains("already owned by summary receipt"));

        // Ownerless/ambiguous manifest (`summary_file_name: None`) MUST also be rejected.
        let ownerless = BundleGenerationManifest {
            summary_file_name: None,
            ..foreign_case_manifest
        };
        assert!(!manifest_matches_requested_summary(&ownerless, &lower_sum).unwrap());
        write_private_file_atomic(
            &lower_manifest_path,
            &serde_json::to_vec_pretty(&ownerless).unwrap(),
        )
        .unwrap();
        let err_ambig = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &lower_sum,
            &enc_path,
            &key_path,
            b"lower-receipt",
            b"lower-enc",
            valid_key,
        )
        .expect_err("publisher MUST refuse to overwrite ambiguous ownerless manifest");
        assert!(format!("{err_ambig:#}").contains("ambiguous manifest"));
    }

    #[cfg(unix)]
    #[test]
    fn test_r11_m6_exclusive_absent_install_catches_apfs_unicode_and_concurrent_collision() {
        let dir = TestTempDir::new("r11-m6-exclusive-absent-install");

        // 1. Portable Unix test: destination 1 is initially absent, then collides at install time
        //    (`CreateTargetBeforeInstallIndex(1)`): exclusive no-replace MUST fail with collision
        //    error, preserve destination 1's existing bytes, AND roll back newly installed dest 0!
        let d0 = dir.path().join("first.audit.enc");
        let d1 = dir.path().join("second.audit.key");
        let err_conc = commit_generation_files_atomic(
            dir.path(),
            &[
                (&d0, b"first-payload", "encrypted audit archive"),
                (&d1, b"second-payload", "audit archive key"),
            ],
            GenerationFault::CreateTargetBeforeInstallIndex(1),
        )
        .expect_err("exclusive absent install MUST reject pre-existing colliding destination");
        assert!(
            format!("{err_conc:#}").contains("destination already exists"),
            "unexpected exclusive collision error: {err_conc:#}"
        );
        assert!(
            !d0.exists(),
            "newly installed first destination MUST be rolled back when second destination collides"
        );
        assert_eq!(
            fs::read(&d1).unwrap(),
            b"concurrently-created-target",
            "existing colliding destination MUST NOT be overwritten"
        );

        // 2. macOS APFS Unicode canonical normalization collision (NFC `caf\u{00e9}` vs NFD
        //    `cafe\u{0301}`) when BOTH destinations are initially absent: `write_encrypted_audit_files`
        //    MUST fail closed on exclusive install and roll back leaving NEITHER file on disk!
        #[cfg(target_os = "macos")]
        {
            let norm_dir = TestTempDir::new("r11-m6-apfs-nfc-nfd");
            let probe_nfc = norm_dir.path().join("probe-caf\u{00e9}");
            let probe_nfd = norm_dir.path().join("probe-cafe\u{0301}");
            fs::write(&probe_nfc, b"norm").unwrap();
            let normalizes_unicode = probe_nfd.exists();
            let _ = fs::remove_file(&probe_nfc);

            if normalizes_unicode {
                let enc_nfc = norm_dir.path().join("caf\u{00e9}.audit");
                let key_nfd = norm_dir.path().join("cafe\u{0301}.audit");
                let archive = LocalAuditArchive {
                    version: LOCAL_AUDIT_ARCHIVE_VERSION,
                    host: "api.openai.com".to_string(),
                    conn_id: 66,
                    turns: vec![make_turn_entry(1, b"nfc", b"nfd")],
                };
                let err_norm = write_encrypted_audit_files(&archive, &enc_nfc, &key_nfd)
                    .expect_err("initially absent NFC/NFD colliding destinations MUST fail closed");
                assert!(
                    format!("{err_norm:#}").contains("destination already exists")
                        || format!("{err_norm:#}").contains("must be distinct"),
                    "unexpected NFC/NFD collision error: {err_norm:#}"
                );
                assert!(
                    !enc_nfc.exists() && !key_nfd.exists(),
                    "rollback MUST remove NFC ciphertext after NFD key collision (no clobbered file)"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r11_m7_shared_lock_ordering_dedup_collision_guards_and_exported_helpers() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let dir = TestTempDir::new("r11-m7-shared-lock-ordering");
        let sum_path = dir.path().join("conn-7.summary.receipt.json");
        let enc_path = dir.path().join("conn-7.audit.enc");
        let key_path = dir.path().join("conn-7.audit.key");
        let enc_lock = standalone_audit_lock_path(&enc_path).unwrap();
        let enc_tx = standalone_audit_tx_path(&enc_path).unwrap();
        assert_eq!(enc_lock, dir.path().join(".conn-7.audit.enc.lock"));
        assert_eq!(enc_tx, dir.path().join(".conn-7.audit.enc.tx.json"));

        // 1. Reject output destinations colliding with `.{enc_name}.lock` or `.{enc_name}.tx.json`.
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let err_pub_enc_lock = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_path,
            &enc_path,
            &enc_lock,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("key colliding with standalone enc lock MUST be rejected");
        assert!(format!("{err_pub_enc_lock:#}").contains("collides with internal"));

        let err_pub_enc_tx = persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_path,
            &enc_path,
            &enc_tx,
            b"sum",
            b"enc",
            valid_key,
        )
        .expect_err("key colliding with standalone tx marker MUST be rejected");
        assert!(format!("{err_pub_enc_tx:#}").contains("collides with internal"));

        let archive_check = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 7,
            turns: vec![make_turn_entry(1, b"r", b"p")],
        };
        let err_standalone_tx = write_encrypted_audit_files(&archive_check, &enc_path, &enc_tx)
            .expect_err("standalone key colliding with tx marker MUST be rejected");
        assert!(format!("{err_standalone_tx:#}").contains("collides with internal"));

        // 2. Holding exclusive `.{enc_name}.lock` blocks `persist_summary_and_audit_bundle_atomic`
        //    until released (proving publisher coordinates with standalone `write_encrypted_audit_files`).
        let held_enc_lock = acquire_bundle_flock(&enc_lock).unwrap();
        let pub_done = Arc::new(AtomicBool::new(false));
        let pub_done_bg = Arc::clone(&pub_done);
        let d_bg = dir.path().to_path_buf();
        let s_bg = sum_path.clone();
        let e_bg = enc_path.clone();
        let k_bg = key_path.clone();
        let publisher = std::thread::spawn(move || {
            persist_summary_and_audit_bundle_atomic(
                &d_bg,
                &s_bg,
                &e_bg,
                &k_bg,
                b"{\"gen\":1}\n",
                b"NLDRAUD1-pub",
                valid_key,
            )
            .unwrap();
            pub_done_bg.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(
            !pub_done.load(Ordering::SeqCst),
            "persist_summary_and_audit_bundle_atomic MUST block while .{{enc}}.lock is held"
        );
        drop(held_enc_lock);
        publisher.join().expect("publisher thread panicked");
        assert!(pub_done.load(Ordering::SeqCst));

        // 3. `generation_bundle_sibling_paths` returns all 3 sibling artifacts for a resolved
        //    generation summary path and empty Vec for a standalone summary path.
        assert!(generation_bundle_sibling_paths(&sum_path).is_empty());
        let (resolved_sum, _) = read_verified_summary_receipt(&sum_path).unwrap();
        let siblings = generation_bundle_sibling_paths(&resolved_sum);
        assert_eq!(siblings.len(), 3);
        let gen_dir = resolved_sum.parent().unwrap();
        assert_eq!(siblings[0], gen_dir.join(GEN_SUMMARY_FILENAME));
        assert_eq!(siblings[1], gen_dir.join(GEN_ENC_FILENAME));
        assert_eq!(siblings[2], gen_dir.join(GEN_KEY_FILENAME));

        // 4. Deduplication prevents self-deadlock when `.<stem>.gen.lock` == `.{enc_name}.lock`
        //    (e.g., `summary = foo.json` -> `.foo.gen.lock` and `enc = foo.gen` -> `.foo.gen.lock`).
        let dedup_dir = TestTempDir::new("r11-m7-lock-dedup");
        let dedup_sum = dedup_dir.path().join("foo.json");
        let dedup_enc = dedup_dir.path().join("foo.gen");
        let dedup_key = dedup_dir.path().join("foo.key");
        assert_eq!(
            generation_manifest_and_lock_paths(&dedup_sum).unwrap().1,
            standalone_audit_lock_path(&dedup_enc).unwrap()
        );
        persist_summary_and_audit_bundle_atomic(
            dedup_dir.path(),
            &dedup_sum,
            &dedup_enc,
            &dedup_key,
            b"{\"dedup\":true}\n",
            b"NLDRAUD1-dedup",
            valid_key,
        )
        .expect("aliased summary_lock and enc_lock MUST deduplicate without self-deadlock");

        // 5. Concurrent `persist_summary_and_audit_bundle_atomic` + `write_encrypted_audit_files`
        //    + direct reader on the SAME `(enc_path, key_path)` MUST NEVER deadlock or tear!
        let stress_dir = TestTempDir::new("r11-m7-concurrent-writers");
        let st_sum = stress_dir.path().join("conn-stress.summary.receipt.json");
        let st_other_sum = stress_dir.path().join("direct-only.summary.receipt.json");
        let st_enc = stress_dir.path().join("shared.audit.enc");
        let st_key = stress_dir.path().join("shared.audit.key");
        write_private_file_atomic(&st_other_sum, b"{\"direct\":true}\n").unwrap();
        let init_arch = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 0,
            turns: vec![make_turn_entry(1, b"init-req", b"init-resp")],
        };
        write_encrypted_audit_files(&init_arch, &st_enc, &st_key).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_r = Arc::clone(&stop);
        let rs = st_other_sum.clone();
        let re = st_enc.clone();
        let rk = st_key.clone();
        let reader = std::thread::spawn(move || {
            let mut count = 0usize;
            while !stop_r.load(Ordering::Relaxed) || count < 5 {
                let b = read_verified_generation_bundle(&rs, &re, &rk).unwrap();
                let mut k = [0u8; 32];
                hex::decode_to_slice(
                    std::str::from_utf8(b.key_bytes.as_slice()).unwrap().trim(),
                    &mut k,
                )
                .unwrap();
                let dec = decrypt_audit_archive(&b.enc_bytes, &k)
                    .expect("concurrent bundle publisher and standalone writer MUST NEVER tear (enc, key)");
                assert_eq!(dec.turns.len(), 1);
                count += 1;
            }
        });

        let sd = stress_dir.path().to_path_buf();
        let ps = st_sum.clone();
        let pe = st_enc.clone();
        let pk = st_key.clone();
        let bundle_writer = std::thread::spawn(move || {
            for i in 1u64..15u64 {
                let arch = LocalAuditArchive {
                    version: LOCAL_AUDIT_ARCHIVE_VERSION,
                    host: "api.openai.com".to_string(),
                    conn_id: 100 + i,
                    turns: vec![make_turn_entry(
                        1,
                        format!("pub-req-{i}").as_bytes(),
                        format!("pub-resp-{i}").as_bytes(),
                    )],
                };
                let key = generate_audit_key().unwrap();
                let ct = encrypt_audit_archive(&arch, &key).unwrap();
                let key_line = format!("{}\n", hex::encode(key.as_slice()));
                persist_summary_and_audit_bundle_atomic(
                    &sd,
                    &ps,
                    &pe,
                    &pk,
                    format!("{{\"pub\":{i}}}\n").as_bytes(),
                    &ct,
                    key_line.as_bytes(),
                )
                .unwrap();
            }
        });

        for i in 1u64..15u64 {
            let arch = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.openai.com".to_string(),
                conn_id: 200 + i,
                turns: vec![make_turn_entry(
                    1,
                    format!("standalone-req-{i}").as_bytes(),
                    format!("standalone-resp-{i}").as_bytes(),
                )],
            };
            write_encrypted_audit_files(&arch, &st_enc, &st_key).unwrap();
        }
        bundle_writer.join().expect("bundle_writer thread panicked");
        stop.store(true, Ordering::Relaxed);
        reader.join().expect("reader thread panicked");
    }

    #[cfg(unix)]
    #[test]
    fn test_r11_m8_standalone_tx_crash_recovery_and_direct_reader_fail_closed() {
        let decode_key_bytes = |raw: &[u8]| -> [u8; 32] {
            let mut k = [0u8; 32];
            hex::decode_to_slice(std::str::from_utf8(raw).unwrap().trim(), &mut k).unwrap();
            k
        };

        let dir = TestTempDir::new("r11-m8-standalone-tx-recovery");
        let sum_path = dir.path().join("standalone.summary.receipt.json");
        let enc_path = dir.path().join("standalone.audit.enc");
        let key_path = dir.path().join("standalone.audit.key");
        let tx_path = standalone_audit_tx_path(&enc_path).unwrap();
        write_private_file_atomic(&sum_path, b"{\"standalone\":true}\n").unwrap();

        let arch_v1 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 1,
            turns: vec![make_turn_entry(1, b"v1-req", b"v1-resp")],
        };
        let arch_v2 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 2,
            turns: vec![make_turn_entry(1, b"v2-req", b"v2-resp")],
        };
        let arch_v3 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 3,
            turns: vec![make_turn_entry(1, b"v3-req", b"v3-resp")],
        };
        let arch_v4 = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 4,
            turns: vec![make_turn_entry(1, b"v4-req", b"v4-resp")],
        };

        // 1. Clean v1 write leaves NO `.tx.json` marker behind.
        write_encrypted_audit_files(&arch_v1, &enc_path, &key_path).unwrap();
        assert!(!tx_path.exists());
        let v1_enc_bytes = fs::read(&enc_path).unwrap();
        let v1_key_bytes = fs::read(&key_path).unwrap();

        // 2. Simulate SIGKILL mid-rotation after installing v2 `enc_path` and BEFORE installing v2
        //    `key_path`: `enc_path` is now v2, `key_path` is still v1, and `.tx.json` remains!
        assert!(
            write_encrypted_audit_files_inner(
                &arch_v2,
                &enc_path,
                &key_path,
                GenerationFault::SimulateCrashAfterRenameIndex(0),
            )
            .is_err()
        );
        assert!(tx_path.is_file(), "crash mid-rotation MUST leave .tx.json on disk");
        assert_ne!(fs::read(&enc_path).unwrap(), v1_enc_bytes);
        assert_eq!(fs::read(&key_path).unwrap(), v1_key_bytes);

        // Direct reader MUST fail closed with interrupted-rotation error (NEVER returning torn v2/v1).
        let err_read = read_verified_generation_bundle(&sum_path, &enc_path, &key_path)
            .expect_err("direct reader MUST reject mismatched pair when .tx.json is present");
        assert!(
            format!("{err_read:#}").contains("interrupted standalone audit rotation detected"),
            "unexpected interrupted-rotation reader error: {err_read:#}"
        );

        // 3. Subsequent `write_encrypted_audit_files(&arch_v3, ...)` automatically recovers from
        //    the backup dir, cleans up `.tx.json` + backup dir, and cleanly installs v3!
        write_encrypted_audit_files(&arch_v3, &enc_path, &key_path)
            .expect("writer MUST recover from interrupted standalone rotation and succeed");
        assert!(!tx_path.exists());
        let b3 = read_verified_generation_bundle(&sum_path, &enc_path, &key_path).unwrap();
        assert_eq!(
            decrypt_audit_archive(&b3.enc_bytes, &decode_key_bytes(b3.key_bytes.as_slice()))
                .unwrap(),
            arch_v3
        );

        // 4. Simulate crash AFTER BOTH v4 files + dir fsync committed, right BEFORE unlinking
        //    `.tx.json`: direct reader sees both digests match and returns v4 cleanly, AND a
        //    subsequent writer finalizes/removes `.tx.json` cleanly!
        assert!(
            write_encrypted_audit_files_inner(
                &arch_v4,
                &enc_path,
                &key_path,
                GenerationFault::SimulateCrashBeforeTxUnlink,
            )
            .is_err()
        );
        assert!(tx_path.is_file());
        let b4 = read_verified_generation_bundle(&sum_path, &enc_path, &key_path)
            .expect("committed pair matching .tx.json digests MUST remain readable");
        assert_eq!(
            decrypt_audit_archive(&b4.enc_bytes, &decode_key_bytes(b4.key_bytes.as_slice()))
                .unwrap(),
            arch_v4
        );
        write_encrypted_audit_files(&arch_v1, &enc_path, &key_path)
            .expect("writer MUST finalize already-committed .tx.json before writing next version");
        assert!(!tx_path.exists());

        // 5. Unrecoverable crash (backup dir deleted while `.tx.json` marks torn state): writer
        //    MUST fail closed cleanly and preserve `.tx.json`!
        assert!(
            write_encrypted_audit_files_inner(
                &arch_v2,
                &enc_path,
                &key_path,
                GenerationFault::SimulateCrashAfterRenameIndex(0),
            )
            .is_err()
        );
        let marker = read_and_validate_standalone_tx_marker(&tx_path)
            .unwrap()
            .unwrap();
        let bdir = dir.path().join(marker.backup_dir_name.unwrap());
        fs::remove_dir_all(&bdir).unwrap();
        let err_unrec = write_encrypted_audit_files(&arch_v3, &enc_path, &key_path)
            .expect_err("writer MUST fail closed when crash-recovery backup directory is missing");
        assert!(
            format!("{err_unrec:#}").contains("cannot recover interrupted standalone audit rotation"),
            "unexpected unrecoverable crash error: {err_unrec:#}"
        );
        assert!(
            tx_path.is_file(),
            ".tx.json MUST remain on disk when crash recovery cannot complete"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_r11_l10_gen_dir_owner_and_mode_validation_and_openat() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = TestTempDir::new("r11-l10-gen-dir-perms");
        let sum_path = dir.path().join("conn-l10.summary.receipt.json");
        let enc_path = dir.path().join("conn-l10.audit.enc");
        let key_path = dir.path().join("conn-l10.audit.key");
        let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";

        persist_summary_and_audit_bundle_atomic(
            dir.path(),
            &sum_path,
            &enc_path,
            &key_path,
            b"{\"l10\":true}\n",
            b"NLDRAUD1-l10",
            valid_key,
        )
        .unwrap();

        let (resolved_sum, _, _) =
            resolve_generation_bundle_paths(&sum_path, &enc_path, &key_path).unwrap();
        let gen_dir = resolved_sum.parent().unwrap().to_path_buf();
        assert_eq!(fs::metadata(&gen_dir).unwrap().permissions().mode() & 0o777, 0o700);

        // Loosening generation directory permissions (group/world bits non-zero) MUST fail closed
        // across ALL three verified generation readers!
        for bad_mode in [0o755, 0o710, 0o705] {
            fs::set_permissions(&gen_dir, fs::Permissions::from_mode(bad_mode)).unwrap();

            let err_bundle = read_verified_generation_bundle(&sum_path, &enc_path, &key_path)
                .expect_err("overly permissive gen_dir MUST be rejected by read_verified_generation_bundle");
            assert!(
                format!("{err_bundle:#}").contains("overly permissive mode"),
                "unexpected bundle error for mode {bad_mode:04o}: {err_bundle:#}"
            );

            let err_sum = read_verified_summary_receipt(&sum_path)
                .expect_err("overly permissive gen_dir MUST be rejected by read_verified_summary_receipt");
            assert!(
                format!("{err_sum:#}").contains("overly permissive mode"),
                "unexpected summary error for mode {bad_mode:04o}: {err_sum:#}"
            );

            let err_res = resolve_generation_bundle_paths(&sum_path, &enc_path, &key_path)
                .expect_err("overly permissive gen_dir MUST be rejected by resolve_generation_bundle_paths");
            assert!(
                format!("{err_res:#}").contains("overly permissive mode"),
                "unexpected resolve error for mode {bad_mode:04o}: {err_res:#}"
            );
        }

        // Restoring strict `0o700` allows all three verified readers to succeed cleanly via `openat`.
        fs::set_permissions(&gen_dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(read_verified_generation_bundle(&sum_path, &enc_path, &key_path).is_ok());
        assert!(read_verified_summary_receipt(&sum_path).is_ok());
        assert!(resolve_generation_bundle_paths(&sum_path, &enc_path, &key_path).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn test_r11_l11_dir_cleanup_guard_removes_orphan_dir_on_set_permissions_error() {
        let dir = TestTempDir::new("r11-l11-dir-cleanup-guard");

        let err_gen = create_private_immutable_gen_dir_with_perms_hook(dir.path(), "conn-11", |_| {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected set_permissions failure on gen dir",
            ))
        })
        .expect_err("set_permissions error MUST propagate from create_private_immutable_gen_dir");
        assert!(format!("{err_gen:#}").contains("injected set_permissions failure on gen dir"));

        let err_bak = create_private_backup_dir_with_perms_hook(dir.path(), |_| {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected set_permissions failure on backup dir",
            ))
        })
        .expect_err("set_permissions error MUST propagate from create_private_backup_dir");
        assert!(format!("{err_bak:#}").contains("injected set_permissions failure on backup dir"));

        let leftovers: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            leftovers.is_empty(),
            "RAII DirCleanupGuard MUST remove newly created directories on set_permissions failure (found {leftovers:?})"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_r12_h3_m4_m5_m6_m7_l1_l2_tx_recovery_backup_retention_and_non_utf8_paths() {
        use std::os::unix::ffi::OsStringExt as _;
        use std::os::unix::fs::MetadataExt as _;

        let valid_key_v1 = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let valid_key_v2 = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        let valid_key_v3 = b"3333333333333333333333333333333333333333333333333333333333333333\n";
        let make_arch = |cid: u64| LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: cid,
            turns: vec![make_turn_entry(
                1,
                format!("req-{cid}").as_bytes(),
                format!("resp-{cid}").as_bytes(),
            )],
        };

        // 1. [R12-NS-M4] `commit_detailed` on `.tx.json` marker: post-rename fsync failure MUST
        //    retain the backup directory so the next rotation recovers cleanly; AND rollback/commit
        //    marker-unlink/sync failures MUST retain the backup directory and propagate errors!
        {
            let dir = TestTempDir::new("r12-m4-tx-backup-retention");
            let enc_path = dir.path().join("m4.audit.enc");
            let key_path = dir.path().join("m4.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();
            write_encrypted_audit_files(&make_arch(1), &enc_path, &key_path).unwrap();
            let v1_enc = fs::read(&enc_path).unwrap();
            let v1_key = fs::read(&key_path).unwrap();

            // (a) Post-rename sync error on `.tx.json`: marker IS visible AND backup dir RETAINED!
            let err_tx_sync = write_encrypted_audit_files_inner(
                &make_arch(2),
                &enc_path,
                &key_path,
                GenerationFault::FailTxMarkerPostRenameSync,
            )
            .expect_err("post-rename fsync error on .tx.json MUST fail");
            assert!(format!("{err_tx_sync:#}").contains("retaining backup directory"));
            assert!(tx_path.is_file(), ".tx.json is visible after rename");
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let bdir = dir.path().join(marker.backup_dir_name.unwrap());
            assert!(
                bdir.is_dir(),
                "backup dir MUST be retained when .tx.json post-rename fsync fails"
            );
            // Subsequent write recovers cleanly using the retained backup dir!
            write_encrypted_audit_files(&make_arch(3), &enc_path, &key_path).unwrap();
            assert!(!tx_path.exists());
            assert!(!bdir.exists());

            // (b) [R15-M6] On rollback, backups are durably deleted AFTER transitioning `.tx.json`
            //     to `cleanup_only` and BEFORE unlinking `.tx.json` so plaintext key backups NEVER
            //     outlive their recovery record!
            //     - If backup cleanup ITSELF fails (`FailBackupDirCleanupOnRollback`), `.tx.json`
            //       (`cleanup_only`) AND the backup dir are BOTH retained so retry cleans up!
            //     - If `.tx.json` unlink/sync fails AFTER backups are already durably removed, the
            //       error propagates with ZERO orphaned backup directories left behind, and retry
            //       retires any remaining `cleanup_only` `.tx.json` cleanly!
            {
                let err_bak_rb = write_encrypted_audit_files_inner(
                    &make_arch(4),
                    &enc_path,
                    &key_path,
                    GenerationFault::FailBackupDirCleanupOnRollback(1),
                )
                .expect_err("backup cleanup failure on rollback MUST propagate");
                assert!(
                    format!("{err_bak_rb:#}").contains("retaining cleanup_only transaction marker"),
                    "unexpected rollback backup cleanup error: {err_bak_rb:#}"
                );
                assert!(tx_path.is_file(), ".tx.json MUST be retained when backup cleanup fails");
                let m_cleanup = read_and_validate_standalone_tx_marker(&tx_path)
                    .unwrap()
                    .unwrap();
                assert_eq!(m_cleanup.phase, StandaloneTxPhase::CleanupOnly);
                let bdir_retained = dir.path().join(m_cleanup.backup_dir_name.unwrap());
                assert!(bdir_retained.is_dir());
                // Subsequent write recovers `cleanup_only` marker and deletes backup dir + marker!
                write_encrypted_audit_files(&make_arch(5), &enc_path, &key_path).unwrap();
                assert!(!tx_path.exists());
                assert!(!bdir_retained.exists());
            }

            for fault in [
                GenerationFault::FailTxUnlinkOnRollback(1),
                GenerationFault::FailTxUnlinkSyncOnRollback(1),
            ] {
                let err_rb =
                    write_encrypted_audit_files_inner(&make_arch(4), &enc_path, &key_path, fault)
                        .expect_err("marker cleanup failure on rollback MUST propagate");
                assert!(
                    format!("{err_rb:#}").contains("removed backups"),
                    "unexpected rollback marker error: {err_rb:#}"
                );
                let backup_dirs: Vec<PathBuf> = fs::read_dir(dir.path())
                    .unwrap()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(is_valid_backup_dir_name)
                    })
                    .collect();
                assert!(
                    backup_dirs.is_empty(),
                    "[R15-M6] backup directory MUST already be durably deleted BEFORE unlinking .tx.json ({fault:?})"
                );
                if tx_path.exists() {
                    write_encrypted_audit_files(&make_arch(5), &enc_path, &key_path).unwrap();
                    assert!(!tx_path.exists());
                }
            }

            // (c) [R15-M6] On commit:
            //     - If backup cleanup fails (`FailBackupDirCleanupOnCommit`), `.tx.json` is
            //       RETAINED so subsequent recovery cleans up the backup dir and `.tx.json`!
            //     - On `FailTxUnlinkSyncOnCommit`, backups were ALREADY durably removed BEFORE
            //       unlinking `.tx.json`, so zero plaintext backup keys can outlive `.tx.json`!
            {
                let err_bak_commit = write_encrypted_audit_files_inner(
                    &make_arch(6),
                    &enc_path,
                    &key_path,
                    GenerationFault::FailBackupDirCleanupOnCommit,
                )
                .expect_err("backup cleanup failure on commit MUST propagate");
                assert!(format!("{err_bak_commit:#}").contains("retaining transaction marker"));
                assert!(tx_path.is_file(), ".tx.json MUST remain on disk until backups are removed");
                let m_commit = read_and_validate_standalone_tx_marker(&tx_path)
                    .unwrap()
                    .unwrap();
                let bdir_commit = dir.path().join(m_commit.backup_dir_name.unwrap());
                assert!(bdir_commit.is_dir());
                recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                    .expect("committed recovery must clean up retained backup dir and marker");
                assert!(!tx_path.exists());
                assert!(!bdir_commit.exists());
            }

            let err_commit_sync = write_encrypted_audit_files_inner(
                &make_arch(7),
                &enc_path,
                &key_path,
                GenerationFault::FailTxUnlinkSyncOnCommit,
            )
            .expect_err("post-commit marker parent fsync failure MUST propagate");
            assert!(format!("{err_commit_sync:#}").contains("marker parent fsync failure"));
            let retained: Vec<PathBuf> = fs::read_dir(dir.path())
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(is_valid_backup_dir_name)
                })
                .collect();
            assert!(
                retained.is_empty(),
                "[R15-M6] backup dir MUST already be deleted before unlinking .tx.json on commit"
            );
            assert_ne!(fs::read(&enc_path).unwrap(), v1_enc);
            assert_ne!(fs::read(&key_path).unwrap(), v1_key);
        }

        // 2. [R12-NS-M5] Non-destructive validation in `recover_stale_standalone_audit_tx`:
        //    (a) On first write (`!had_prev_enc`, `!had_prev_key`), crash after installing `enc`,
        //        then create an independent file at `key`: recovery MUST preserve the independent
        //        file AND `.tx.json` AND leave `enc` untouched!
        //    (b) On rotation (`had_prev_enc`, `had_prev_key`), corrupt `backup_key_file`: recovery
        //        MUST fail BEFORE mutating `enc`!
        {
            let dir = TestTempDir::new("r12-m5-nondestructive-recovery");
            let enc_path = dir.path().join("first.audit.enc");
            let key_path = dir.path().join("first.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(10),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            assert!(enc_path.is_file());
            assert!(!key_path.exists());
            let installed_enc = fs::read(&enc_path).unwrap();

            // Independently created file placed at previously-absent `key_path`.
            let independent_data = b"independent-user-file-do-not-delete\n";
            fs::write(&key_path, independent_data).unwrap();
            let err_indep = write_encrypted_audit_files(&make_arch(11), &enc_path, &key_path)
                .expect_err("recovery MUST NOT delete independently created file at !had_prev path");
            assert!(format!("{err_indep:#}").contains("independently created"));
            assert_eq!(
                fs::read(&key_path).unwrap(),
                independent_data,
                "independent file at previously-absent path MUST be preserved untouched"
            );
            assert_eq!(
                fs::read(&enc_path).unwrap(),
                installed_enc,
                "enc_path MUST NOT be mutated before all recovery validations pass"
            );
            assert!(tx_path.is_file(), ".tx.json MUST be preserved on conflict");

            // Removing the conflicting independent file allows recovery to remove ONLY the
            // matching staged `enc_path` and complete cleanly!
            fs::remove_file(&key_path).unwrap();
            write_encrypted_audit_files(&make_arch(11), &enc_path, &key_path).unwrap();
            assert!(!tx_path.exists());

            // (b) Corrupt backup key during rotation crash -> Phase 1 rejects BEFORE restoring enc!
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(12),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            let enc_after_crash = fs::read(&enc_path).unwrap();
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let bdir = dir.path().join(marker.backup_dir_name.unwrap());
            let bkey = bdir.join(marker.backup_key_file.unwrap());
            fs::write(&bkey, b"corrupted-backup-key").unwrap();
            let err_corrupt = write_encrypted_audit_files(&make_arch(13), &enc_path, &key_path)
                .expect_err("corrupted backup key MUST fail recovery before mutating enc");
            assert!(format!("{err_corrupt:#}").contains("SHA-256 verification"));
            assert_eq!(
                fs::read(&enc_path).unwrap(),
                enc_after_crash,
                "enc_path MUST NOT be partially restored when backup_key fails Phase-1 validation"
            );
            assert!(tx_path.is_file());
        }

        // 3. [R12-NS-M6] 3-file bundle compatibility transaction marker covers summary receipt too!
        {
            let dir = TestTempDir::new("r12-m6-bundle-tx-summary");
            let sum_path = dir.path().join("conn-m6.summary.receipt.json");
            let enc_path = dir.path().join("conn-m6.audit.enc");
            let key_path = dir.path().join("conn-m6.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_path,
                &enc_path,
                &key_path,
                b"{\"v\":1}\n",
                b"NLDRAUD1-v1",
                valid_key_v1,
            )
            .unwrap();

            // Simulate crash AFTER installing v2 `enc` (idx 0) and v2 `key` (idx 1), BEFORE
            // installing v2 `summary` (idx 2)!
            assert!(
                persist_summary_and_audit_bundle_atomic_inner(
                    dir.path(),
                    &sum_path,
                    &enc_path,
                    &key_path,
                    b"{\"v\":2}\n",
                    b"NLDRAUD1-v2",
                    valid_key_v2,
                    GenerationFault::SimulateCrashAfterRenameIndex(1),
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            assert_eq!(fs::read(&enc_path).unwrap(), b"NLDRAUD1-v2");
            assert_eq!(fs::read(&key_path).unwrap(), valid_key_v2);
            assert_eq!(fs::read(&sum_path).unwrap(), b"{\"v\":1}\n");

            // Marker MUST record summary target and digest!
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            assert!(marker.summary_sha256.is_some());
            assert_eq!(marker.had_prev_summary, Some(true));

            // Direct reader MUST fail closed (NOT accept v1 summary with v2 enc/key)!
            let direct_err = read_direct_bundle_files(&sum_path, &enc_path, &key_path, None, None)
                .expect_err("direct reader MUST reject 3-file tx interrupted before summary install");
            assert!(format!("{direct_err:#}").contains("interrupted standalone audit rotation"));

            // Recovery MUST NOT declare committed (since summary is still v1); it MUST roll back
            // ALL THREE compatibility files to v1 and clear `.tx.json`!
            recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &key_path,
                Some(&sum_path),
            )
            .unwrap();
            assert!(!tx_path.exists());
            assert_eq!(fs::read(&enc_path).unwrap(), b"NLDRAUD1-v1");
            assert_eq!(fs::read(&key_path).unwrap(), valid_key_v1);
            assert_eq!(fs::read(&sum_path).unwrap(), b"{\"v\":1}\n");

            // Now simulate crash AFTER all 3 files installed (`SimulateCrashBeforeTxUnlink`):
            // direct reader AND recovery BOTH accept committed 3-file state cleanly!
            assert!(
                persist_summary_and_audit_bundle_atomic_inner(
                    dir.path(),
                    &sum_path,
                    &enc_path,
                    &key_path,
                    b"{\"v\":3}\n",
                    b"NLDRAUD1-v3",
                    valid_key_v3,
                    GenerationFault::SimulateCrashBeforeTxUnlink,
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            let b3 = read_direct_bundle_files(&sum_path, &enc_path, &key_path, None, None)
                .expect("committed 3-file bundle tx matching all 3 digests MUST read cleanly");
            assert_eq!(b3.summary_bytes, b"{\"v\":3}\n");
            assert_eq!(b3.enc_bytes, b"NLDRAUD1-v3");
            recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &key_path,
                Some(&sum_path),
            )
            .unwrap();
            assert!(!tx_path.exists());
        }

        // 4. [R12-NS-M7] Lossless hex encoding for non-UTF-8 Unix paths in `StandaloneAuditTxMarker`
        //    round-trips across crash recovery cleanly (where filesystem permits non-UTF-8 names,
        //    plus direct lossless round-trip verification of `encode_path_bytes_hex` / `decode_path_bytes_hex`).
        {
            let raw_non_utf8 = PathBuf::from(std::ffi::OsString::from_vec(
                b"/tmp/dir-\xff/key-\xfe.audit.key".to_vec(),
            ));
            let enc_hex = encode_path_bytes_hex(&raw_non_utf8);
            let dec = decode_path_bytes_hex(&enc_hex, "test").unwrap();
            assert_eq!(dec, raw_non_utf8);

            let dir = TestTempDir::new("r12-m7-non-utf8-parent");
            let non_utf8_sub = dir
                .path()
                .join(std::ffi::OsString::from_vec(b"sub-\xff".to_vec()));
            if fs::create_dir(&non_utf8_sub).is_ok() {
                let enc_p = non_utf8_sub.join("conn-m7.audit.enc");
                let key_p =
                    non_utf8_sub.join(std::ffi::OsString::from_vec(b"key-\xfe.audit.key".to_vec()));
                write_encrypted_audit_files(&make_arch(20), &enc_p, &key_p).unwrap();
                assert!(
                    write_encrypted_audit_files_inner(
                        &make_arch(21),
                        &enc_p,
                        &key_p,
                        GenerationFault::SimulateCrashAfterRenameIndex(0),
                    )
                    .is_err()
                );
                write_encrypted_audit_files(&make_arch(22), &enc_p, &key_p)
                    .expect("crash recovery MUST round-trip non-UTF-8 parent and key paths losslessly");
            }
        }

        // 5. [R12-NS-L1] `restore_from_backup` skips no-op hard-link+rename when backup and target
        //    share the exact same inode, leaving ZERO `.restore-*` stray files!
        {
            let dir = TestTempDir::new("r12-l1-restore-noop");
            let target = dir.path().join("unchanged.audit.key");
            let backup_dir = create_private_backup_dir(dir.path()).unwrap();
            let backup = backup_dir.join("1-unchanged.audit.key");
            write_private_file_atomic(&target, valid_key_v1).unwrap();
            backup_existing_file(
                &target,
                &backup,
                MAX_AUDIT_KEY_FILE_BYTES as u64,
                "audit archive key",
            )
            .unwrap();
            assert_eq!(
                fs::symlink_metadata(&target).unwrap().ino(),
                fs::symlink_metadata(&backup).unwrap().ino()
            );
            restore_from_backup(
                &backup,
                &target,
                MAX_AUDIT_KEY_FILE_BYTES as u64,
                "audit archive key",
            )
            .unwrap();
            let stray_restores: Vec<String> = fs::read_dir(dir.path())
                .unwrap()
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| name.contains(".restore-"))
                .collect();
            assert!(
                stray_restores.is_empty(),
                "restore_from_backup on unchanged hard-linked inode MUST leave zero .restore-* files (found {stray_restores:?})"
            );
        }

        // 6. [R12-NS-L2] Previous-file hashing failure (e.g. oversized existing `audit.key`) MUST
        //    clean up the backup directory via RAII `BackupDirCleanupGuard` (zero leaked backups!).
        {
            let dir = TestTempDir::new("r12-l2-hash-err-cleanup");
            let enc_path = dir.path().join("oversize.audit.enc");
            let key_path = dir.path().join("oversize.audit.key");
            write_private_file_atomic(&enc_path, b"old-enc").unwrap();
            let oversized_key = vec![b'a'; MAX_AUDIT_KEY_FILE_BYTES + 128];
            write_private_file_atomic(&key_path, &oversized_key).unwrap();

            let err = write_encrypted_audit_files(&make_arch(30), &enc_path, &key_path)
                .expect_err("oversized existing key MUST fail during backup hashing");
            assert!(format!("{err:#}").contains("exceeds maximum allowed size"));

            let leaked_backups: Vec<String> = fs::read_dir(dir.path())
                .unwrap()
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| is_valid_backup_dir_name(name))
                .collect();
            assert!(
                leaked_backups.is_empty(),
                "BackupDirCleanupGuard MUST clean up backup dir when previous-file hashing fails (found {leaked_backups:?})"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r12_m3_m8_m9_m10_apfs_locks_reader_acls_unicode_matching_and_protected_paths() {
        let valid_key = b"4444444444444444444444444444444444444444444444444444444444444444\n";

        // 1. [R12-NS-M10] `dir_is_case_sensitive_for_path`, case-alias-aware
        //    `generation_bundle_sibling_paths`, and unified `collect_bundle_protected_paths`.
        {
            let dir = TestTempDir::new("r12-m10-protected-paths");
            let sum_path = dir.path().join("conn-m10.summary.receipt.json");
            let enc_path = dir.path().join("conn-m10.audit.enc");
            let key_path = dir.path().join("conn-m10.audit.key");
            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_path,
                &enc_path,
                &key_path,
                b"{\"m10\":true}\n",
                b"NLDRAUD1-m10",
                valid_key,
            )
            .unwrap();

            let (resolved_sum, _) = read_verified_summary_receipt(&sum_path).unwrap();
            let gen_dir = resolved_sum.parent().unwrap();
            let gen_dir_name = gen_dir.file_name().unwrap().to_str().unwrap();

            // Check `dir_is_case_sensitive_for_path` agrees with live probe.
            let p_lo = dir.path().join("cs_probe.txt");
            let p_hi = dir.path().join("CS_PROBE.TXT");
            fs::write(&p_lo, b"x").unwrap();
            let live_cs = !p_hi.exists();
            let _ = fs::remove_file(&p_lo);
            assert_eq!(dir_is_case_sensitive_for_path(dir.path()), live_cs);

            // Direct-generation layout protection (including parent `.gen.json` and `.gen.lock`)!
            let direct_protected =
                collect_bundle_protected_paths(&resolved_sum, &resolved_sum, None, None);
            let (manifest_p, lock_p) = generation_manifest_and_lock_paths(&sum_path).unwrap();
            assert!(direct_protected.contains(&gen_dir.join(GEN_SUMMARY_FILENAME)));
            assert!(direct_protected.contains(&gen_dir.join(GEN_ENC_FILENAME)));
            assert!(direct_protected.contains(&gen_dir.join(GEN_KEY_FILENAME)));
            assert!(direct_protected.contains(&manifest_p));
            assert!(direct_protected.contains(&lock_p));
            assert!(direct_protected.contains(&sum_path));
            assert!(direct_protected.contains(&enc_path));
            assert!(direct_protected.contains(&key_path));
            assert!(direct_protected.contains(&standalone_audit_lock_path(&enc_path).unwrap()));
            assert!(direct_protected.contains(&standalone_audit_tx_path(&enc_path).unwrap()));

            // On case-insensitive volumes, uppercase alias of direct generation summary MUST still
            // identify `audit.enc`, `audit.key`, AND parent `.gen.json` / `.gen.lock`!
            if !live_cs {
                let upper_direct = dir
                    .path()
                    .join(gen_dir_name.to_ascii_uppercase())
                    .join("SUMMARY.RECEIPT.JSON");
                let siblings = generation_bundle_sibling_paths(&upper_direct);
                assert_eq!(siblings.len(), 3);
                assert_eq!(siblings[0], gen_dir.join(GEN_SUMMARY_FILENAME));
                assert_eq!(siblings[1], gen_dir.join(GEN_ENC_FILENAME));
                assert_eq!(siblings[2], gen_dir.join(GEN_KEY_FILENAME));

                let upper_protected =
                    collect_bundle_protected_paths(&upper_direct, &upper_direct, None, None);
                assert!(upper_protected.contains(&gen_dir.join(GEN_KEY_FILENAME)));
                assert!(upper_protected.contains(&gen_dir.join(GEN_ENC_FILENAME)));
                assert!(upper_protected.contains(&manifest_p));
                assert!(upper_protected.contains(&lock_p));
            }
        }

        // 2. [R12-NS-M3 + R12-NS-M9] macOS APFS Unicode NFC/NFD tests:
        //    - Open-first `(dev, ino)` deduplication prevents self-deadlock on NFC vs NFD lock names.
        //    - Post-open alias check rejects destination NFC/NFD-aliasing a newly created lock inode.
        //    - `names_match_in_dir` & `read_verified_summary_receipt` under simulated case-sensitive
        //      APFS match NFC vs NFD manifest owner (returning gen-v2, NOT stale v1 compat copy!).
        #[cfg(target_os = "macos")]
        {
            struct CaseSensitivityResetGuard;
            impl Drop for CaseSensitivityResetGuard {
                fn drop(&mut self) {
                    TEST_CASE_SENSITIVE_OVERRIDE.set(None);
                }
            }
            let _reset = CaseSensitivityResetGuard;

            let dir = TestTempDir::new("r12-m3-m9-apfs-nfc-nfd");
            let nfc_probe = dir.path().join("caf\u{00e9}.probe");
            let nfd_probe = dir.path().join("cafe\u{0301}.probe");
            fs::write(&nfc_probe, b"p").unwrap();
            let apfs_normalizes = nfd_probe.exists();
            let _ = fs::remove_file(&nfc_probe);

            if apfs_normalizes {
                // (a) [R12-NS-M3] NFC vs NFD lock paths MUST deduplicate by `(dev, ino)` without
                //     self-deadlock!
                let nfc_sum = dir.path().join("caf\u{00e9}.json");
                let nfd_enc = dir.path().join("cafe\u{0301}.gen");
                let key_p = dir.path().join("cafe.key");
                persist_summary_and_audit_bundle_atomic(
                    dir.path(),
                    &nfc_sum,
                    &nfd_enc,
                    &key_p,
                    b"{\"nfc\":true}\n",
                    b"NLDRAUD1-nfc",
                    valid_key,
                )
                .expect("NFC vs NFD lock sidecars MUST deduplicate by (dev, ino) without deadlock");

                // (b) [R12-NS-M3] Destination NFD-aliasing an initially-absent NFC lockfile MUST
                //     be caught by the post-open alias check BEFORE overwriting the lock!
                let alias_dir = TestTempDir::new("r12-m3-apfs-dest-lock-alias");
                let a_sum = alias_dir.path().join("caf\u{00e9}.json");
                let a_enc = alias_dir.path().join("x.audit.enc");
                let a_key = alias_dir.path().join(".cafe\u{0301}.gen.lock");
                let err_alias = persist_summary_and_audit_bundle_atomic(
                    alias_dir.path(),
                    &a_sum,
                    &a_enc,
                    &a_key,
                    b"{\"alias\":true}\n",
                    b"NLDRAUD1-alias",
                    valid_key,
                )
                .expect_err("destination NFD-aliasing newly created NFC lock MUST fail closed");
                assert!(
                    format!("{err_alias:#}").contains("lock")
                        || format!("{err_alias:#}").contains("aliases")
                        || format!("{err_alias:#}").contains("collides"),
                    "unexpected post-open lock alias error: {err_alias:#}"
                );

                // (c) [R12-NS-M9] Under simulated case-sensitive APFS (`case_sensitive == true`),
                //     opening NFD spelling after an interrupted v2 update MUST match the NFC
                //     manifest owner and return v2 (NEVER falling back to stale v1 compat copy!).
                TEST_CASE_SENSITIVE_OVERRIDE.set(Some(true));
                let m9_dir = TestTempDir::new("r12-m9-cs-apfs-nfc-nfd");
                let m9_sum_nfc = m9_dir.path().join("caf\u{00e9}.json");
                let m9_sum_nfd = m9_dir.path().join("cafe\u{0301}.json");
                let m9_enc = m9_dir.path().join("m9.audit.enc");
                let m9_key = m9_dir.path().join("m9.audit.key");
                persist_summary_and_audit_bundle_atomic(
                    m9_dir.path(),
                    &m9_sum_nfc,
                    &m9_enc,
                    &m9_key,
                    b"{\"gen\":1}\n",
                    b"NLDRAUD1-g1",
                    valid_key,
                )
                .unwrap();
                // Publish v2 manifest + gen dir, simulating crash before v2 updates compat summary.
                let _ = persist_summary_and_audit_bundle_atomic_inner(
                    m9_dir.path(),
                    &m9_sum_nfc,
                    &m9_enc,
                    &m9_key,
                    b"{\"gen\":2}\n",
                    b"NLDRAUD1-g2",
                    valid_key,
                    GenerationFault::FailBeforeRenameIndex(0),
                );
                assert_eq!(fs::read(&m9_sum_nfc).unwrap(), b"{\"gen\":1}\n");
                assert!(
                    names_match_in_dir(m9_dir.path(), "caf\u{00e9}.json", "cafe\u{0301}.json"),
                    "names_match_in_dir MUST match NFC/NFD same-entry spellings even on case-sensitive APFS"
                );
                assert!(
                    !names_match_in_dir(m9_dir.path(), "sample.json", "sample.JSON"),
                    "ASCII case variants MUST still stay distinct on case-sensitive APFS"
                );
                let (_, v2_bytes) = read_verified_summary_receipt(&m9_sum_nfd).unwrap();
                assert_eq!(
                    v2_bytes, b"{\"gen\":2}\n",
                    "NFD lookup on case-sensitive APFS MUST resolve manifest v2, NOT fall back to stale v1 compat copy"
                );
                TEST_CASE_SENSITIVE_OVERRIDE.set(None);
            }
        }

        // 3. [R12-NS-M8] macOS readers (`open_verified_gen_dir`, `open_gen_file_verified`,
        //    `read_private_key_bytes`) MUST reject extended ACLs on existing 0o700 gen dirs and
        //    0o600 key files!
        #[cfg(target_os = "macos")]
        {
            let dir = TestTempDir::new("r12-m8-reader-acl-reject");
            let sum_path = dir.path().join("conn-m8.summary.receipt.json");
            let enc_path = dir.path().join("conn-m8.audit.enc");
            let key_path = dir.path().join("conn-m8.audit.key");
            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_path,
                &enc_path,
                &key_path,
                b"{\"m8\":true}\n",
                b"NLDRAUD1-m8",
                valid_key,
            )
            .unwrap();
            let (resolved_sum, _, resolved_key) =
                resolve_generation_bundle_paths(&sum_path, &enc_path, &key_path).unwrap();
            let gen_dir = resolved_sum.parent().unwrap();

            // Attach extended ACL to `0o600` standalone `key_path`.
            let acl_ok = std::process::Command::new("chmod")
                .args(["+a", "everyone allow read"])
                .arg(&key_path)
                .status()
                .is_ok_and(|s| s.success());
            if acl_ok {
                let err_key = read_private_key_bytes(&key_path)
                    .expect_err("read_private_key_bytes MUST reject extended ACL on 0o600 key");
                assert!(format!("{err_key:#}").contains("extended ACL"));
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&key_path)
                    .status();

                // Attach extended ACL to `0o600` generation `audit.key`.
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow read"])
                    .arg(&resolved_key)
                    .status();
                let err_gen_key =
                    read_verified_generation_bundle(&sum_path, &enc_path, &key_path)
                        .expect_err("open_gen_file_verified MUST reject extended ACL on gen audit.key");
                assert!(format!("{err_gen_key:#}").contains("extended ACL"));
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&resolved_key)
                    .status();

                // Attach extended ACL to `0o700` generation directory.
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow search,list"])
                    .arg(gen_dir)
                    .status();
                let err_gen_dir = read_verified_summary_receipt(&sum_path)
                    .expect_err("open_verified_gen_dir MUST reject extended ACL on 0o700 gen dir");
                assert!(format!("{err_gen_dir:#}").contains("extended ACL"));
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(gen_dir)
                    .status();

                // Clean again -> succeeds!
                assert!(read_verified_generation_bundle(&sum_path, &enc_path, &key_path).is_ok());
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r13_h4_h5_m2_m3_m4_m5_m6_m7_l1_summary_hardening() {
        use std::os::unix::fs::PermissionsExt as _;

        let valid_key_v1 = b"1111111111111111111111111111111111111111111111111111111111111111\n";
        let valid_key_v2 = b"2222222222222222222222222222222222222222222222222222222222222222\n";
        let make_arch = |conn_id: u64| LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id,
            host: "api.anthropic.com".to_string(),
            turns: vec![],
        };

        // --------------------------------------------------------------------
        // 1. [R13-H4] `.tx.json` ACL rejection + strict caller summary binding
        //    in `recover_stale_standalone_audit_tx` and `read_direct_bundle_files`!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-h4-tx-summary-binding");
            let sum_path = dir.path().join("conn-h4.summary.receipt.json");
            let other_sum = dir.path().join("other-h4.summary.receipt.json");
            let enc_path = dir.path().join("conn-h4.audit.enc");
            let key_path = dir.path().join("conn-h4.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_path,
                &enc_path,
                &key_path,
                b"{\"v\":1}\n",
                b"NLDRAUD1-v1",
                valid_key_v1,
            )
            .unwrap();
            write_private_file_atomic(&other_sum, b"{\"other\":true}\n").unwrap();

            // Simulate mid-flight crash of a 3-file bundle rotation before summary install.
            assert!(
                persist_summary_and_audit_bundle_atomic_inner(
                    dir.path(),
                    &sum_path,
                    &enc_path,
                    &key_path,
                    b"{\"v\":2}\n",
                    b"NLDRAUD1-v2",
                    valid_key_v2,
                    GenerationFault::SimulateCrashAfterRenameIndex(1),
                )
                .is_err()
            );
            assert!(tx_path.is_file());

            // (a) Standalone caller (`write_encrypted_audit_files`, passing `expected_summary_path = None`)
            //     MUST FAIL CLOSED and refuse to touch `sum_path` or clear `.tx.json`!
            let standalone_err = write_encrypted_audit_files(&make_arch(1), &enc_path, &key_path)
                .expect_err("standalone writer MUST refuse to recover a 3-file bundle tx marker");
            assert!(
                format!("{standalone_err:#}").contains("3-file bundle transaction"),
                "unexpected standalone 3-file rejection: {standalone_err:#}"
            );
            assert!(tx_path.is_file(), ".tx.json must remain intact on standalone refusal");
            assert_eq!(fs::read(&sum_path).unwrap(), b"{\"v\":1}\n");

            // (b) Bundle caller passing a DIFFERENT `expected_summary_path` MUST ALSO fail closed!
            let wrong_sum_err = recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &key_path,
                Some(&other_sum),
            )
            .expect_err("recovery with mismatched expected_summary_path MUST fail closed");
            assert!(format!("{wrong_sum_err:#}").contains("different summary target"));
            assert_eq!(fs::read(&other_sum).unwrap(), b"{\"other\":true}\n");
            assert!(tx_path.is_file());

            // (c) On macOS, an extended ACL on `.tx.json` MUST be rejected by `read_and_validate_standalone_tx_marker`!
            #[cfg(target_os = "macos")]
            {
                let acl_ok = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow write"])
                    .arg(&tx_path)
                    .status()
                    .is_ok_and(|s| s.success());
                if acl_ok {
                    let acl_err = read_and_validate_standalone_tx_marker(&tx_path)
                        .expect_err(".tx.json with extended ACL MUST be rejected");
                    assert!(format!("{acl_err:#}").contains("extended ACL"));
                    let _ = std::process::Command::new("chmod")
                        .args(["-N"])
                        .arg(&tx_path)
                        .status();
                }
            }

            // (d) Direct bundle reader with a DIFFERENT summary path MUST fail closed even if the
            //     3-file marker's actual summary file matches!
            recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &key_path,
                Some(&sum_path),
            )
            .unwrap();
            assert!(!tx_path.exists());
            assert!(
                persist_summary_and_audit_bundle_atomic_inner(
                    dir.path(),
                    &sum_path,
                    &enc_path,
                    &key_path,
                    b"{\"v\":2}\n",
                    b"NLDRAUD1-v2",
                    valid_key_v2,
                    GenerationFault::SimulateCrashBeforeTxUnlink,
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            assert!(
                read_direct_bundle_files(&other_sum, &enc_path, &key_path, None, None).is_err(),
                "read_direct_bundle_files MUST reject 3-file marker referencing a different summary path"
            );
            assert!(
                read_direct_bundle_files(&sum_path, &enc_path, &key_path, None, None).is_ok(),
                "read_direct_bundle_files with matching summary path MUST succeed"
            );
        }

        // --------------------------------------------------------------------
        // 2. [R13-H5] Trusted non-replaceable staging namespace & retained dirfd
        //    inode verification across commit & Drop cleanup!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-h5-staging-namespace");
            let gw_dir = dir.path().join("group-writable-770");
            fs::create_dir(&gw_dir).unwrap();
            fs::set_permissions(&gw_dir, fs::Permissions::from_mode(0o770)).unwrap();
            let err_gw = stage_private_temp_file(&gw_dir.join("secret.key"), valid_key_v1, "key")
                .err()
                .expect("non-sticky 0o770 parent directory MUST be rejected");
            assert!(
                format!("{err_gw:#}").contains("untrusted/replaceable parent directory"),
                "unexpected 0o770 error: {err_gw:#}"
            );

            let ww_dir = dir.path().join("world-writable-777");
            fs::create_dir(&ww_dir).unwrap();
            fs::set_permissions(&ww_dir, fs::Permissions::from_mode(0o777)).unwrap();
            assert!(
                stage_private_temp_file(&ww_dir.join("secret.key"), valid_key_v1, "key").is_err(),
                "non-sticky 0o777 parent directory MUST be rejected"
            );
            // Restore permissions for clean teardown.
            let _ = fs::set_permissions(&gw_dir, fs::Permissions::from_mode(0o700));
            let _ = fs::set_permissions(&ww_dir, fs::Permissions::from_mode(0o700));

            // Sticky owner-owned directory (`0o1777`) MUST be accepted!
            let sticky_dir = dir.path().join("sticky-1777");
            fs::create_dir(&sticky_dir).unwrap();
            fs::set_permissions(&sticky_dir, fs::Permissions::from_mode(0o1777)).unwrap();
            let sticky_target = sticky_dir.join("ok.key");
            write_private_file_atomic(&sticky_target, valid_key_v1).unwrap();
            assert_eq!(fs::read(&sticky_target).unwrap(), valid_key_v1);
            let _ = fs::set_permissions(&sticky_dir, fs::Permissions::from_mode(0o700));

            // Replacing staged file's inode before `commit` MUST fail closed via `fstatat` inode
            // check, NEVER publish the attacker's bytes, AND Drop MUST NOT unlink the unrelated inode!
            let target = dir.path().join("inode-pin.key");
            let staged = stage_private_temp_file(&target, valid_key_v1, "audit key").unwrap();
            let tmp_path = staged.tmp_path.clone();
            // Keep the first inode allocated so the replacement always has a distinct identity.
            fs::rename(&tmp_path, dir.path().join("original-stage")).unwrap();
            fs::write(&tmp_path, b"attacker-replacement-bytes").unwrap();
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).unwrap();
            let replace_err = staged
                .commit(&target, "audit key")
                .expect_err("replaced staging inode MUST fail commit");
            assert!(
                format!("{replace_err:#}").contains("was replaced before commit"),
                "unexpected inode mismatch error: {replace_err:#}"
            );
            assert!(!target.exists(), "tampered bytes must never be published");
            assert!(
                tmp_path.exists(),
                "Drop must only unlink matching staged_inode, not an unrelated replacement"
            );

            // Unmodified dropped `StagedPrivateFile` cleanly removes its own temp file via `unlinkat`.
            let drop_target = dir.path().join("drop-clean.key");
            let drop_staged =
                stage_private_temp_file(&drop_target, valid_key_v1, "audit key").unwrap();
            let drop_tmp = drop_staged.tmp_path.clone();
            assert!(drop_tmp.is_file());
            drop(drop_staged);
            assert!(!drop_tmp.exists(), "Drop must unlink staged file via retained dirfd");
        }

        // --------------------------------------------------------------------
        // 3. [R13-M2] Phase-1 digest check on `had_prev == true` preserves any
        //    third independently written destination file and `.tx.json`!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-m2-third-file-preserve");
            let enc_path = dir.path().join("m2.audit.enc");
            let key_path = dir.path().join("m2.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(1), &enc_path, &key_path).unwrap();
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(2),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            let enc_before = fs::read(&enc_path).unwrap();

            // Independently replace `key_path` with a third value matching NEITHER v1 nor v2!
            let third_bytes = b"9999999999999999999999999999999999999999999999999999999999999999\n";
            write_private_file_atomic(&key_path, third_bytes).unwrap();

            let err = recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &key_path,
                None,
            )
            .expect_err("rollback MUST refuse to overwrite independently modified file");
            assert!(
                format!("{err:#}").contains("independently modified"),
                "unexpected M2 error: {err:#}"
            );
            assert_eq!(fs::read(&key_path).unwrap(), third_bytes);
            assert_eq!(
                fs::read(&enc_path).unwrap(),
                enc_before,
                "Phase 1 failure must leave all targets untouched"
            );
            assert!(tx_path.is_file(), ".tx.json must remain preserved on conflict");
        }

        // --------------------------------------------------------------------
        // 4. [R13-M3 + R13-H3 helper + R13-M4] `verify_private_file_fd_owner_mode_and_acl`,
        //    Linux remote ACL magic classifier, and `FS_CASEFOLD_FL` flag detection!
        // --------------------------------------------------------------------
        {
            assert!(linux_fs_type_uses_uninspected_remote_acls(0x6969));
            assert!(linux_fs_type_uses_uninspected_remote_acls(0x517B));
            assert!(linux_fs_type_uses_uninspected_remote_acls(
                (0xFF53_4D42u32 as i32) as i64
            ));
            assert!(linux_fs_type_uses_uninspected_remote_acls(
                (0xFE53_4D42u32 as i32) as i64
            ));
            assert!(!linux_fs_type_uses_uninspected_remote_acls(0xEF53));

            assert!(linux_fs_flags_indicate_casefold(0x4000_0000));
            assert!(linux_fs_flags_indicate_casefold(0x4008_0000));
            assert!(!linux_fs_flags_indicate_casefold(0x0008_0000));
            assert!(!linux_fs_flags_indicate_casefold(0));

            let dir = TestTempDir::new("r13-h3-private-fd-helper");
            let secret = dir.path().join("hmac.key");
            write_private_file_atomic(&secret, &[0x42u8; 32]).unwrap();
            let f_ok = fs::File::open(&secret).unwrap();
            verify_private_file_fd_owner_mode_and_acl(&f_ok, &secret, "HMAC key").unwrap();

            // Non-0600 mode rejected.
            fs::set_permissions(&secret, fs::Permissions::from_mode(0o640)).unwrap();
            assert!(verify_private_file_fd_owner_mode_and_acl(&f_ok, &secret, "HMAC key").is_err());
            fs::set_permissions(&secret, fs::Permissions::from_mode(0o600)).unwrap();

            // Multiply-linked (`nlink == 2`) rejected.
            let alias = dir.path().join("hmac.alias");
            fs::hard_link(&secret, &alias).unwrap();
            assert!(verify_private_file_fd_owner_mode_and_acl(&f_ok, &secret, "HMAC key").is_err());
            fs::remove_file(&alias).unwrap();

            // Extended ACL on `0o600` file rejected on macOS.
            #[cfg(target_os = "macos")]
            {
                let acl_ok = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow read"])
                    .arg(&secret)
                    .status()
                    .is_ok_and(|s| s.success());
                if acl_ok {
                    assert!(
                        verify_private_file_fd_owner_mode_and_acl(&f_ok, &secret, "HMAC key")
                            .is_err(),
                        "extended ACL on 0o600 key MUST be rejected"
                    );
                    let _ = std::process::Command::new("chmod")
                        .args(["-N"])
                        .arg(&secret)
                        .status();
                }
            }
            verify_private_file_fd_owner_mode_and_acl(&f_ok, &secret, "HMAC key").unwrap();
        }

        // --------------------------------------------------------------------
        // 5. [R13-M5] Distinct hard-link names pointing at the same inode MUST NOT
        //    match in `names_match_in_dir` or acquire the same manifest ownership!
        // --------------------------------------------------------------------
        {
            struct ResetCaseOverride;
            impl Drop for ResetCaseOverride {
                fn drop(&mut self) {
                    TEST_CASE_SENSITIVE_OVERRIDE.set(None);
                }
            }
            let _reset = ResetCaseOverride;
            TEST_CASE_SENSITIVE_OVERRIDE.set(Some(false));

            let dir = TestTempDir::new("r13-m5-hardlink-manifest-owner");
            let sum_a = dir.path().join("run.json");
            let sum_b = dir.path().join("run.summary.receipt.json");
            let enc = dir.path().join("run.audit.enc");
            let key = dir.path().join("run.audit.key");

            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_a,
                &enc,
                &key,
                b"{\"owner\":\"run.json\"}\n",
                b"NLDRAUD1-m5-a",
                valid_key_v1,
            )
            .unwrap();

            // Create a hard link with a colliding manifest stem (`run.summary.receipt.json` -> `.run.gen.json`).
            fs::hard_link(&sum_a, &sum_b).unwrap();
            assert!(
                !names_match_in_dir(dir.path(), "run.json", "run.summary.receipt.json"),
                "distinct hard links MUST NOT match in names_match_in_dir on case-insensitive volumes"
            );
            assert!(
                names_match_in_dir(dir.path(), "run.json", "RUN.JSON"),
                "case-folded alias of the same entry name MUST still match"
            );

            let owner_err = persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_b,
                &enc,
                &key,
                b"{\"owner\":\"hijacked\"}\n",
                b"NLDRAUD1-m5-b",
                valid_key_v2,
            )
            .expect_err("distinct hard-linked summary name MUST NOT acquire manifest ownership");
            assert!(
                format!("{owner_err:#}").contains("already owned by summary receipt"),
                "unexpected M5 owner error: {owner_err:#}"
            );
        }

        // --------------------------------------------------------------------
        // 6. [R13-M6] `copy_regular_file_nofollow_to_private` enforces `max_bytes`
        //    BEFORE creating `dst` and DURING bounded streaming copy!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-m6-bounded-copy");
            let src_ok = dir.path().join("exact.key");
            let dst_ok = dir.path().join("exact.copy");
            write_private_file_atomic(&src_ok, &[b'a'; 64]).unwrap();
            copy_regular_file_nofollow_to_private(&src_ok, &dst_ok, 64, "audit key").unwrap();
            assert_eq!(fs::read(&dst_ok).unwrap(), vec![b'a'; 64]);

            let src_big = dir.path().join("oversize.key");
            let dst_big = dir.path().join("oversize.copy");
            write_private_file_atomic(&src_big, &[b'b'; 65]).unwrap();
            let err_big =
                copy_regular_file_nofollow_to_private(&src_big, &dst_big, 64, "audit key")
                    .expect_err("oversized source MUST be rejected before copying");
            assert!(format!("{err_big:#}").contains("exceeds maximum allowed size"));
            assert!(
                !dst_big.exists(),
                "oversized copy must not leave destination file behind"
            );
        }

        // --------------------------------------------------------------------
        // 7. [R13-M7] Transaction-owned staging temp files (including plaintext
        //    `audit.key`) recorded in `.tx.json` are cleaned up on BOTH rollback
        //    AND forward-commit recovery after a simulated `SIGKILL`!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-m7-sigkill-staging-cleanup");
            let enc_path = dir.path().join("m7.audit.enc");
            let key_path = dir.path().join("m7.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(10), &enc_path, &key_path).unwrap();
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(11),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateSigkillAfterRenameIndex(0),
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let staged_key_name = marker
                .staged_key_file
                .clone()
                .expect("marker MUST record staged_key_file before publication");
            let staged_key_path = dir.path().join(&staged_key_name);
            assert!(
                staged_key_path.is_file(),
                "simulated SIGKILL after index 0 must leave uncommitted staged audit.key on disk"
            );

            // Recovery rollback MUST restore v1 AND delete the leaked plaintext key staging file!
            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .unwrap();
            assert!(!tx_path.exists());
            assert!(
                !staged_key_path.exists(),
                "rollback crash recovery MUST unlink leftover staged audit.key temp file"
            );

            // Also verify forward-commit (`already_committed`) recovery cleans up a matching
            // leftover staging temp file while refusing to delete a non-matching file!
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(12),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashBeforeTxUnlink,
                )
                .is_err()
            );
            let marker2 = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let staged_key_name2 = marker2.staged_key_file.unwrap();
            let staged_key_path2 = dir.path().join(&staged_key_name2);
            let staged_enc_name2 = marker2.staged_enc_file.unwrap();
            let staged_enc_path2 = dir.path().join(&staged_enc_name2);
            // Recreate a matching stray key staging file AND a non-matching enc staging file.
            write_private_file_atomic(&staged_key_path2, &fs::read(&key_path).unwrap()).unwrap();
            write_private_file_atomic(&staged_enc_path2, b"unrelated-bytes-must-survive").unwrap();

            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .unwrap();
            assert!(!tx_path.exists());
            assert!(
                !staged_key_path2.exists(),
                "forward-commit recovery MUST unlink digest-matching stray staged key file"
            );
            assert!(
                staged_enc_path2.is_file(),
                "recovery MUST NOT unlink a file whose digest does not match marker staged digest"
            );
        }

        // --------------------------------------------------------------------
        // 8. [R13-L1] Index-based backup filenames (`bak-0.bin`, `bak-1.bin`) allow
        //    valid Unix destination basenames containing `\` to recover cleanly!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r13-l1-backslash-basename");
            let enc_path = dir.path().join("run-l1.audit.enc");
            let key_path = dir.path().join("key\\slash.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(40), &enc_path, &key_path).unwrap();
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(41),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .expect("marker for backslash basename MUST pass validation")
                .unwrap();
            assert_eq!(marker.backup_enc_file.as_deref(), Some("bak-0.bin"));
            assert_eq!(marker.backup_key_file.as_deref(), Some("bak-1.bin"));

            // Subsequent write recovers cleanly and installs v3!
            write_encrypted_audit_files(&make_arch(42), &enc_path, &key_path)
                .expect("recovery for backslash basename MUST succeed");
            assert!(!tx_path.exists());
        }
    }

    #[test]
    fn test_r14_h3_m1_m2_m3_m8_l1_summary_hardening_and_mount_allowlists() {
        let make_arch = |conn_id: u64| LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            conn_id,
            host: "api.anthropic.com".to_string(),
            turns: vec![],
        };

        // --------------------------------------------------------------------
        // 1. [R14] Hardened macOS & Linux mount-permission classifiers.
        // --------------------------------------------------------------------
        {
            const MNT_LOCAL: u32 = 0x0000_1000;
            const MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;
            for ok_fs in ["apfs", "APFS", "hfs", "ufs", "tmpfs", "zfs"] {
                assert!(macos_mount_enforces_posix_permissions(MNT_LOCAL, ok_fs).is_ok());
                assert!(macos_mount_enforces_posix_permissions(0, ok_fs).is_err());
                assert!(
                    macos_mount_enforces_posix_permissions(MNT_LOCAL | MNT_IGNORE_OWNERSHIP, ok_fs)
                        .is_err()
                );
            }
            for bad_fs in [
                "msdos", "exfat", "ntfs", "smbfs", "nfs", "afpfs", "webdav", "fuse", "macfuse",
                "osxfuse", "lifs", "devfs", "",
            ] {
                assert!(macos_mount_enforces_posix_permissions(MNT_LOCAL, bad_fs).is_err());
            }

            for ok_magic in [
                0x0000_EF53i64,
                0x0102_1994i64,
                0x5846_5342i64,
                0x9123_683Eu32 as i64,
                (0x9123_683Eu32 as i32) as i64,
                0x794C_7630i64,
                0x2FC1_2FC1i64,
                0xF2F5_2010u32 as i64,
                (0xF2F5_2010u32 as i32) as i64,
                0x8584_58F6u32 as i64,
                (0x8584_58F6u32 as i32) as i64,
                0xCA45_1A4Eu32 as i64,
                (0xCA45_1A4Eu32 as i32) as i64,
                0x0000_F15Fi64,
                0x3153_464Ai64,
                0x5265_4973i64,
            ] {
                assert!(linux_fs_type_is_trusted_local_posix(ok_magic));
            }
            for bad_magic in [
                0x6573_5546i64,                  // FUSE / SSHFS
                0x0000_6969i64,                  // NFS
                0x0000_517Bi64,                  // SMB
                0xFF53_4D42u32 as i64,           // CIFS
                (0xFF53_4D42u32 as i32) as i64,  // CIFS sign-extended
                (0xFE53_4D42u32 as i32) as i64,  // SMB2 sign-extended
                0x0000_4D44i64,                  // VFAT / MSDOS
                0x2011_BAB0i64,                  // exFAT
                0x5346_544Ei64,                  // NTFS
                0x7366_746Ei64,                  // NTFS3
                0x0102_1997i64,                  // 9p
                0x0001_0000_0000_EF53u64 as i64, // upper-bit spoof
            ] {
                assert!(!linux_fs_type_is_trusted_local_posix(bad_magic));
            }

            // Linux ancestor POSIX ACL parser: read-only non-owner ACE passes, write ACE fails,
            // malformed payload fails closed.
            let build_acl = |entries: &[(u16, u16)]| {
                let mut out = Vec::new();
                out.extend_from_slice(&2u32.to_le_bytes());
                for &(tag, perm) in entries {
                    out.extend_from_slice(&tag.to_le_bytes());
                    out.extend_from_slice(&perm.to_le_bytes());
                    out.extend_from_slice(&u32::MAX.to_le_bytes());
                }
                out
            };
            assert!(linux_posix_acl_grants_non_owner_write(b"bad"));
            assert!(!linux_posix_acl_grants_non_owner_write(&build_acl(&[
                (0x01, 0x07), // ACL_USER_OBJ rwx
                (0x04, 0x05), // ACL_GROUP_OBJ r-x
                (0x10, 0x05), // ACL_MASK r-x
                (0x20, 0x05), // ACL_OTHER r-x
            ])));
            assert!(linux_posix_acl_grants_non_owner_write(&build_acl(&[
                (0x01, 0x07), // ACL_USER_OBJ rwx
                (0x02, 0x06), // ACL_USER rw-
                (0x10, 0x06), // ACL_MASK rw-
            ])));
        }

        // --------------------------------------------------------------------
        // 2. [R14-H3] Root-anchored trusted ancestor walk in
        //    `open_verified_parent_dir_no_acl`: rejects group/world-writable
        //    non-sticky ancestors even when the final parent is 0o700, and
        //    accepts sticky / owner-only ancestors; rejects symlink loops!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let dir = TestTempDir::new("r14-h3-ancestor-walk");
            let replaceable_ancestor = dir.path().join("replaceable-ancestor");
            let private_child = replaceable_ancestor.join("private-child");
            fs::create_dir(&replaceable_ancestor).unwrap();
            fs::create_dir(&private_child).unwrap();
            fs::set_permissions(&private_child, fs::Permissions::from_mode(0o700)).unwrap();
            fs::set_permissions(&replaceable_ancestor, fs::Permissions::from_mode(0o775)).unwrap();

            let err = open_verified_parent_dir_no_acl(&private_child, "audit key")
                .expect_err("non-sticky group-writable strict ancestor MUST be rejected");
            assert!(
                format!("{err:#}").contains("ancestor directory"),
                "unexpected error: {err:#}"
            );
            assert!(
                write_private_file_atomic(&private_child.join("k.key"), b"secret").is_err(),
                "private write under replaceable ancestor MUST fail closed"
            );

            // Setting sticky bit (0o1775) protects ancestor against untrusted rename/replacement.
            fs::set_permissions(&replaceable_ancestor, fs::Permissions::from_mode(0o1775)).unwrap();
            open_verified_parent_dir_no_acl(&private_child, "audit key")
                .expect("sticky ancestor + 0o700 parent MUST pass ancestor walk");
            fs::set_permissions(&replaceable_ancestor, fs::Permissions::from_mode(0o700)).unwrap();

            // Symlink cycle in parent path fails closed cleanly.
            let loop_a = dir.path().join("loop_a");
            let loop_b = dir.path().join("loop_b");
            std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
            std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
            let err_loop = open_verified_parent_dir_no_acl(&loop_a, "audit key")
                .expect_err("symlink loop in parent path MUST fail closed");
            assert!(
                format!("{err_loop:#}").contains("too many symlinks"),
                "unexpected loop error: {err_loop:#}"
            );
        }

        // --------------------------------------------------------------------
        // 3. [R14-M1] Recovery binds to recorded parent + directory entry,
        //    rejecting distinct hard-link names even when sharing `(dev, ino)`!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            let dir = TestTempDir::new("r14-m1-hardlink-recovery-binding");
            let enc_path = dir.path().join("m1.audit.enc");
            let key_path = dir.path().join("m1.audit.key");
            let evil_key_hardlink = dir.path().join("evil-hardlink.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(50), &enc_path, &key_path).unwrap();
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(51),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            assert!(tx_path.is_file());

            // Create a hard link to `key_path` under a DIFFERENT directory-entry name.
            fs::hard_link(&key_path, &evil_key_hardlink).unwrap();
            assert!(
                paths_refer_to_same_target(&key_path, &evil_key_hardlink).unwrap(),
                "paths_refer_to_same_target matches hard links by inode"
            );
            assert!(
                !paths_refer_to_same_dir_entry(&key_path, &evil_key_hardlink).unwrap(),
                "paths_refer_to_same_dir_entry MUST reject distinct hard-link names"
            );

            let err = recover_stale_standalone_audit_tx(
                &tx_path,
                dir.path(),
                &enc_path,
                &evil_key_hardlink,
                None,
            )
            .expect_err("recovery MUST reject a different hard-link name for the recorded key");
            assert!(
                format!("{err:#}").contains("different targets"),
                "unexpected error: {err:#}"
            );
            assert!(
                tx_path.is_file(),
                "rejected hard-link recovery MUST leave .tx.json intact"
            );

            // Real target names still recover cleanly!
            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .expect("recovery with exact recorded target names must succeed");
            assert!(!tx_path.exists());

            // Also verify 3-file bundle recovery rejects a hard-linked summary alias!
            let sum_path = dir.path().join("m1-bundle.summary.receipt.json");
            let b_enc = dir.path().join("m1-bundle.audit.enc");
            let b_key = dir.path().join("m1-bundle.audit.key");
            let evil_sum_hardlink = dir.path().join("evil-hardlink.summary.receipt.json");
            let b_tx = standalone_audit_tx_path(&b_enc).unwrap();
            let valid_key = b"1111111111111111111111111111111111111111111111111111111111111111\n";
            persist_summary_and_audit_bundle_atomic(
                dir.path(),
                &sum_path,
                &b_enc,
                &b_key,
                b"v1-sum",
                b"v1-enc",
                valid_key,
            )
            .unwrap();
            assert!(
                commit_generation_files_atomic_with_tx(
                    dir.path(),
                    &[
                        (&b_enc, b"v2-enc", "encrypted audit archive"),
                        (&b_key, valid_key, "audit archive key"),
                        (&sum_path, b"v2-sum", "summary receipt"),
                    ],
                    Some(StandaloneTxContext {
                        tx_path: &b_tx,
                        enc_idx: 0,
                        key_idx: 1,
                        summary_idx: Some(2),
                        superseded_gen_dir: None,
                    }),
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            fs::hard_link(&sum_path, &evil_sum_hardlink).unwrap();
            let err_sum = recover_stale_standalone_audit_tx(
                &b_tx,
                dir.path(),
                &b_enc,
                &b_key,
                Some(&evil_sum_hardlink),
            )
            .expect_err("3-file recovery MUST reject distinct hard-link summary name");
            assert!(
                format!("{err_sum:#}").contains("different summary target"),
                "unexpected summary hard-link error: {err_sum:#}"
            );
            assert!(b_tx.is_file());
            recover_stale_standalone_audit_tx(&b_tx, dir.path(), &b_enc, &b_key, Some(&sum_path))
                .expect("3-file recovery with exact summary name must succeed");
            assert!(!b_tx.exists());
        }

        // --------------------------------------------------------------------
        // 4. [R14-M2] Committed recovery removes a verified staging hard link
        //    sharing the live destination inode (`nlink == 2`, crash between
        //    `linkat` and `unlinkat`) BEFORE retiring `.tx.json`!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;

            let dir = TestTempDir::new("r14-m2-committed-hardlink-staging-cleanup");
            let enc_path = dir.path().join("m2.audit.enc");
            let key_path = dir.path().join("m2.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(60),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashBeforeTxUnlink,
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let staged_key_name = marker.staged_key_file.expect("marker records staged_key_file");
            let staged_key_path = dir.path().join(&staged_key_name);
            let expected_key_bytes = fs::read(&key_path).unwrap();

            // Simulate Linux crash right after `linkat(staged_key, key_path)` and before
            // `unlinkat(staged_key)`: BOTH names point to the EXACT SAME inode (`nlink == 2`)!
            fs::hard_link(&key_path, &staged_key_path).unwrap();
            let kmeta_before = fs::symlink_metadata(&key_path).unwrap();
            let smeta_before = fs::symlink_metadata(&staged_key_path).unwrap();
            assert_eq!(kmeta_before.nlink(), 2);
            assert_eq!(
                (kmeta_before.dev(), kmeta_before.ino()),
                (smeta_before.dev(), smeta_before.ino())
            );

            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .expect("committed recovery MUST unlink verified nlink==2 staging hard link");
            assert!(!tx_path.exists());
            assert!(
                !staged_key_path.exists(),
                "committed recovery MUST remove verified staging hard link sharing live key inode"
            );
            let kmeta_after = fs::symlink_metadata(&key_path).unwrap();
            assert_eq!(
                kmeta_after.nlink(),
                1,
                "live audit.key MUST return to nlink == 1 after staging link removal"
            );
            assert_eq!(fs::read(&key_path).unwrap(), expected_key_bytes);
        }

        // --------------------------------------------------------------------
        // 5. [R14-M3] `.tx.json` is durably published BEFORE any named
        //    plaintext `audit.key` staging file hits disk, so SIGKILL right
        //    after staging (before ANY rename!) — full OR partial write — is
        //    always discovered and cleaned up by recovery!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            let dir = TestTempDir::new("r14-m3-tx-before-staging-key");
            let enc_path = dir.path().join("m3.audit.enc");
            let key_path = dir.path().join("m3.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(70), &enc_path, &key_path).unwrap();
            let v1_enc = fs::read(&enc_path).unwrap();
            let v1_key = fs::read(&key_path).unwrap();

            // Simulate SIGKILL right after staging index 1 (`audit.key`), BEFORE ANY rename!
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(71),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateSigkillAfterStageIndex(1),
                )
                .is_err()
            );
            assert!(
                tx_path.is_file(),
                ".tx.json MUST ALREADY be published before plaintext audit.key staging file is written"
            );
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let staged_enc = dir.path().join(marker.staged_enc_file.as_ref().unwrap());
            let staged_key = dir.path().join(marker.staged_key_file.as_ref().unwrap());
            assert!(staged_enc.is_file());
            assert!(staged_key.is_file());

            // Also simulate a mid-write crash (truncated partial plaintext key prefix on disk!).
            fs::write(&staged_key, b"partial-key-prefix").unwrap();
            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .expect("rollback recovery MUST clean up pre-rename staged key (including partial)");
            assert!(!tx_path.exists());
            assert!(
                !staged_key.exists(),
                "pre-rename staged plaintext key MUST be removed by crash recovery"
            );
            assert!(
                !staged_enc.exists(),
                "pre-rename staged enc MUST be removed by crash recovery"
            );
            assert_eq!(fs::read(&enc_path).unwrap(), v1_enc);
            assert_eq!(fs::read(&key_path).unwrap(), v1_key);
        }

        // --------------------------------------------------------------------
        // 6. [R14-M8] Unified platform-aware basename validation between
        //    manifest publication and `collect_bundle_protected_paths`!
        // --------------------------------------------------------------------
        {
            assert!(!is_safe_manifest_entry_basename(""));
            assert!(!is_safe_manifest_entry_basename("."));
            assert!(!is_safe_manifest_entry_basename(".."));
            assert!(!is_safe_manifest_entry_basename("a/b"));
            assert!(!is_safe_manifest_entry_basename("a\0b"));
            #[cfg(unix)]
            assert!(is_safe_manifest_entry_basename("key\\slash.audit.key"));
            #[cfg(not(unix))]
            assert!(!is_safe_manifest_entry_basename("key\\slash.audit.key"));

            #[cfg(unix)]
            {
                let dir = TestTempDir::new("r14-m8-backslash-key-protected");
                let sum_path = dir.path().join("m8.summary.receipt.json");
                let enc_path = dir.path().join("m8.audit.enc");
                let key_path = dir.path().join("key\\slash.audit.key");
                let valid_key =
                    b"2222222222222222222222222222222222222222222222222222222222222222\n";

                persist_summary_and_audit_bundle_atomic(
                    dir.path(),
                    &sum_path,
                    &enc_path,
                    &key_path,
                    b"m8-sum",
                    b"m8-enc",
                    valid_key,
                )
                .expect("Unix bundle with backslash key basename must publish cleanly");

                // Pass ONLY `sum_path` (no `audit_key_path`) so protection MUST come from the
                // manifest's `key_file_name` via `is_safe_manifest_entry_basename`!
                let protected = collect_bundle_protected_paths(&sum_path, &sum_path, None, None);
                assert!(
                    protected
                        .iter()
                        .any(|p| paths_refer_to_same_dir_entry(p, &key_path).unwrap_or(false)),
                    "collect_bundle_protected_paths MUST protect manifest-recorded backslash key {} (got {protected:?})",
                    key_path.display()
                );
            }
        }

        // --------------------------------------------------------------------
        // 7. [R14-L1] Directory-entry `read_dir` lookup on casefolded Linux
        //    directories (when `allow_canonicalize_fast_path == false`)!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            let dir = TestTempDir::new("r14-l1-casefold-readdir-lookup");
            let real_name = "conn-001.summary.receipt.json";
            let upper_alias = "CONN-001.SUMMARY.RECEIPT.JSON";
            let real_path = dir.path().join(real_name);
            let upper_path = dir.path().join(upper_alias);
            fs::write(&real_path, b"summary").unwrap();

            // Always resolves exact spelling via `read_dir` when fast path is disabled.
            assert_eq!(
                resolve_actual_entry_basename_inner(&real_path, real_name, false, false),
                Some(real_name.to_string())
            );

            // On case-insensitive volumes (and simulated Linux casefolded directories),
            // `resolve_actual_entry_basename_inner(..., case_sensitive=false, allow_canonicalize_fast_path=false)`
            // MUST retrieve the true on-disk spelling via `read_dir` BOTH for `nlink == 1` AND
            // when a distinct hard-link sibling exists in the same directory (`nlink == 2`)!
            if fs::symlink_metadata(&upper_path).is_ok() {
                assert_eq!(
                    resolve_actual_entry_basename_inner(&upper_path, upper_alias, false, false),
                    Some(real_name.to_string()),
                    "casefolded Linux read_dir path MUST return true on-disk spelling for nlink == 1"
                );
                let sibling_link = dir.path().join("other-hardlink.json");
                fs::hard_link(&real_path, &sibling_link).unwrap();
                assert_eq!(
                    resolve_actual_entry_basename_inner(&upper_path, upper_alias, false, false),
                    Some(real_name.to_string()),
                    "casefolded Linux read_dir path MUST disambiguate unique case-insensitive match when nlink == 2"
                );
            }
        }
    }

    #[test]
    fn test_r15_m4_m5_m6_m7_m8_m9_m10_l2_l3_summary_hardening() {
        let make_arch = |conn_id: u64| LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id,
            turns: vec![make_turn_entry(1, b"r15-req", b"r15-resp")],
        };

        // --------------------------------------------------------------------
        // 1. [R15-M4] Recovery opens and verifies EVERY parent directory BEFORE
        //    planning/hashing/mutation, and rechecks target inode identity
        //    immediately before `renameat`/`unlinkat`!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let dir = TestTempDir::new("r15-m4-recovery-pinned-parents");
            let enc_dir = dir.path().join("enc-dir");
            let key_dir = dir.path().join("key-dir");
            fs::create_dir(&enc_dir).unwrap();
            fs::create_dir(&key_dir).unwrap();
            fs::set_permissions(&enc_dir, fs::Permissions::from_mode(0o700)).unwrap();
            fs::set_permissions(&key_dir, fs::Permissions::from_mode(0o700)).unwrap();

            let enc_path = enc_dir.join("m4.audit.enc");
            let key_path = key_dir.join("m4.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();

            write_encrypted_audit_files(&make_arch(1), &enc_path, &key_path).unwrap();
            let v1_enc = fs::read(&enc_path).unwrap();
            let v1_key = fs::read(&key_path).unwrap();

            // Simulate crash mid-rotation after installing `enc_path` (v2) before `key_path`.
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(2),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            assert!(tx_path.is_file());
            let v2_enc = fs::read(&enc_path).unwrap();
            assert_ne!(v2_enc, v1_enc);

            // Make the separate `key_dir` replaceable (world-writable non-sticky 0o777).
            // Recovery MUST fail BEFORE touching `enc_path`, `key_path`, or `.tx.json`!
            fs::set_permissions(&key_dir, fs::Permissions::from_mode(0o777)).unwrap();
            let err_untrusted =
                recover_stale_standalone_audit_tx(&tx_path, &enc_dir, &enc_path, &key_path, None)
                    .expect_err("recovery MUST reject replaceable separate key parent before mutating");
            assert!(
                format!("{err_untrusted:#}").contains("untrusted/replaceable"),
                "unexpected untrusted key parent error: {err_untrusted:#}"
            );
            assert!(tx_path.is_file(), ".tx.json must remain intact on rejected recovery");
            assert_eq!(
                fs::read(&enc_path).unwrap(),
                v2_enc,
                "enc_path must NOT be mutated when separate key parent fails pre-plan verification"
            );

            // Restore key_dir to 0o700 -> recovery restores v1 cleanly!
            fs::set_permissions(&key_dir, fs::Permissions::from_mode(0o700)).unwrap();
            recover_stale_standalone_audit_tx(&tx_path, &enc_dir, &enc_path, &key_path, None)
                .expect("recovery must succeed once key parent is trusted again");
            assert!(!tx_path.exists());
            assert_eq!(fs::read(&enc_path).unwrap(), v1_enc);
            assert_eq!(fs::read(&key_path).unwrap(), v1_key);

            // Verify `restore_from_backup_in_pinned_dirs` enforces pre-mutation `(dev, ino)`
            // recheck and refuses to overwrite a replaced destination!
            let bdir_file = open_verified_parent_dir_no_acl(&enc_dir, "test bdir").unwrap();
            let tdir_file = open_verified_parent_dir_no_acl(&key_dir, "test tdir").unwrap();
            let bak_file_path = enc_dir.join("bak-check.bin");
            write_private_file_atomic(&bak_file_path, b"old-key-content").unwrap();
            let dst_file_path = key_dir.join("target-check.key");
            write_private_file_atomic(&dst_file_path, b"replaced-independent-content").unwrap();
            let c_bak = CString::new("bak-check.bin").unwrap();
            let c_dst = CString::new("target-check.key").unwrap();
            let rname = generate_restore_tmp_name(
                std::ffi::OsStr::new("target-check.key"),
                "audit archive key",
            )
            .unwrap();
            let err_ino = restore_from_backup_in_pinned_dirs(
                &bdir_file,
                &c_bak,
                &bak_file_path,
                &tdir_file,
                &c_dst,
                &dst_file_path,
                &rname,
                Some(Some((0, 0))), // stale mismatched inode!
                1024,
                "audit archive key",
            )
            .expect_err("mismatched expected_dst_inode MUST fail without overwriting target");
            assert!(format!("{err_ino:#}").contains("changed identity"));
            assert_eq!(fs::read(&dst_file_path).unwrap(), b"replaced-independent-content");
            assert!(!key_dir.join(&rname).exists());
        }

        // --------------------------------------------------------------------
        // 2. [R15-M5] `pin_dir` retains distinct verified descriptors per
        //    target even when two paths share `(dev, ino)` (e.g., symlinked
        //    alias or Linux bind mount)!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            let dir = TestTempDir::new("r15-m5-no-dev-ino-collapse");
            let real_sub = dir.path().join("real");
            let alias_sub = dir.path().join("alias");
            create_dir_all_private_durable(&real_sub).unwrap();
            std::os::unix::fs::symlink(&real_sub, &alias_sub).unwrap();
            let enc_path = real_sub.join("m5.audit.enc");
            let key_path = alias_sub.join("m5.audit.key");
            write_encrypted_audit_files(&make_arch(5), &enc_path, &key_path)
                .expect("distinct parent views sharing (dev, ino) must commit cleanly");
            assert!(enc_path.is_file());
            assert!(key_path.is_file());
        }

        // --------------------------------------------------------------------
        // 3. [R15-M6] Plaintext key copies NEVER outlive recovery records:
        //    (a) Crash after writing old-key backup (`Preparing` phase)
        //    (b) Crash after writing unpublished bundle `gen_dir/audit.key`
        //    (c) Crash leaving a journaled `.restore-*` plaintext key copy
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            // (a) SIGKILL right after creating old-key backups before `InFlight` marker.
            let dir = TestTempDir::new("r15-m6-key-lifecycle");
            let enc_path = dir.path().join("m6a.audit.enc");
            let key_path = dir.path().join("m6a.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();
            write_encrypted_audit_files(&make_arch(61), &enc_path, &key_path).unwrap();
            let v1_enc = fs::read(&enc_path).unwrap();
            let v1_key = fs::read(&key_path).unwrap();

            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(62),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateSigkillAfterBackupBeforeInFlight,
                )
                .is_err()
            );
            assert!(
                tx_path.is_file(),
                ".tx.json (Preparing) MUST already be durably published BEFORE old-key backups exist"
            );
            let m_prep = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            assert_eq!(m_prep.phase, StandaloneTxPhase::Preparing);
            let bdir = dir.path().join(m_prep.backup_dir_name.as_ref().unwrap());
            assert!(bdir.join("bak-1.bin").is_file(), "old-key backup was created under Preparing");
            assert!(m_prep.restore_key_file.is_some(), "restore_key_file pre-journaled upfront");

            // Crash recovery removes the untracked backup key dir and retires `.tx.json`!
            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .expect("Preparing phase crash recovery must clean up old-key backups");
            assert!(!tx_path.exists());
            assert!(!bdir.exists(), "old-key backup dir must be durably deleted before marker retirement");
            assert_eq!(fs::read(&enc_path).unwrap(), v1_enc);
            assert_eq!(fs::read(&key_path).unwrap(), v1_key);

            // (b) SIGKILL in bundle publish after syncing unpublished `gen_dir/audit.key` BEFORE
            //     manifest publication -> crash recovery removes the unpublished generation dir!
            let b_dir = TestTempDir::new("r15-m6-unpublished-gen-dir");
            let sum_path = b_dir.path().join("conn-m6.summary.receipt.json");
            let b_enc = b_dir.path().join("conn-m6.audit.enc");
            let b_key = b_dir.path().join("conn-m6.audit.key");
            let b_tx = standalone_audit_tx_path(&b_enc).unwrap();
            let v1_key_bytes =
                b"1111111111111111111111111111111111111111111111111111111111111111\n";
            let v2_key_bytes =
                b"2222222222222222222222222222222222222222222222222222222222222222\n";
            persist_summary_and_audit_bundle_atomic(
                b_dir.path(),
                &sum_path,
                &b_enc,
                &b_key,
                b"v1-sum",
                b"v1-enc",
                v1_key_bytes,
            )
            .unwrap();
            assert!(
                persist_summary_and_audit_bundle_atomic_inner(
                    b_dir.path(),
                    &sum_path,
                    &b_enc,
                    &b_key,
                    b"v2-sum",
                    b"v2-enc",
                    v2_key_bytes,
                    GenerationFault::SimulateSigkillAfterGenDirBeforeManifest,
                )
                .is_err()
            );
            assert!(
                b_tx.is_file(),
                ".tx.json MUST record unpublished generation dir BEFORE gen_dir/audit.key is written"
            );
            let m_gen = read_and_validate_standalone_tx_marker(&b_tx)
                .unwrap()
                .unwrap();
            assert_eq!(m_gen.phase, StandaloneTxPhase::Preparing);
            let unpublished_gen = b_dir.path().join(m_gen.pending_gen_dir.as_ref().unwrap());
            assert!(
                unpublished_gen.join(GEN_KEY_FILENAME).is_file(),
                "unpublished generation dir contains plaintext audit.key prior to recovery"
            );

            // Recovery removes the unpublished generation dir + `.tx.json` while keeping v1 intact!
            recover_stale_standalone_audit_tx(
                &b_tx,
                b_dir.path(),
                &b_enc,
                &b_key,
                Some(&sum_path),
            )
            .expect("recovery must remove unpublished generation dir before retiring marker");
            assert!(!b_tx.exists());
            assert!(
                !unpublished_gen.exists(),
                "unpublished generation dir (and plaintext audit.key) MUST be deleted by recovery"
            );
            let b1 = read_verified_generation_bundle(&sum_path, &b_enc, &b_key).unwrap();
            assert_eq!(b1.summary_bytes, b"v1-sum");
            assert_eq!(b1.key_bytes.as_slice(), v1_key_bytes);

            // (c) Leftover journaled `.restore-*` plaintext key copy is cleaned up by recovery!
            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(63),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateCrashAfterRenameIndex(0),
                )
                .is_err()
            );
            let m_rst = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let restore_key_name = m_rst
                .restore_key_file
                .expect("marker must journal restore_key_file upfront");
            let restore_key_path = dir.path().join(&restore_key_name);
            write_private_file_atomic(&restore_key_path, &v1_key).unwrap();
            assert!(restore_key_path.is_file());
            recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                .expect("recovery must clean up journaled restore_key_file");
            assert!(!tx_path.exists());
            assert!(
                !restore_key_path.exists(),
                "journaled .restore-* plaintext key copy MUST be removed before retiring .tx.json"
            );
        }

        // --------------------------------------------------------------------
        // 4. [R15-M7] `cleanup_staged_temp_files` MUST propagate unexpected
        //    I/O errors (e.g. `EACCES` on chmod 0000 staged plaintext key) and
        //    RETAIN `.tx.json` for retry instead of retiring it!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let dir = TestTempDir::new("r15-m7-propagate-staged-io-err");
            let enc_path = dir.path().join("m7.audit.enc");
            let key_path = dir.path().join("m7.audit.key");
            let tx_path = standalone_audit_tx_path(&enc_path).unwrap();
            write_encrypted_audit_files(&make_arch(70), &enc_path, &key_path).unwrap();

            assert!(
                write_encrypted_audit_files_inner(
                    &make_arch(71),
                    &enc_path,
                    &key_path,
                    GenerationFault::SimulateSigkillAfterStageIndex(1),
                )
                .is_err()
            );
            let marker = read_and_validate_standalone_tx_marker(&tx_path)
                .unwrap()
                .unwrap();
            let staged_key_path = dir.path().join(marker.staged_key_file.as_ref().unwrap());
            assert!(staged_key_path.is_file());

            // Make the staged plaintext key unreadable (`0o000` -> `openat(O_RDONLY)` returns EACCES).
            // (Skip if running as root uid 0, where DAC read bypasses 0o000.)
            if unsafe { libc::geteuid() } != 0 {
                fs::set_permissions(&staged_key_path, fs::Permissions::from_mode(0o000)).unwrap();
                let err_eacces = recover_stale_standalone_audit_tx(
                    &tx_path,
                    dir.path(),
                    &enc_path,
                    &key_path,
                    None,
                )
                .expect_err("EACCES on staged plaintext key MUST fail recovery and retain .tx.json");
                assert!(
                    format!("{err_eacces:#}").contains("openat transaction temp file"),
                    "unexpected staged cleanup I/O error: {err_eacces:#}"
                );
                assert!(
                    tx_path.is_file(),
                    ".tx.json MUST remain on disk for retry after staged temp I/O failure"
                );
                assert!(staged_key_path.exists());

                // Restoring permissions allows retry recovery to clean up BOTH staged key and marker!
                fs::set_permissions(&staged_key_path, fs::Permissions::from_mode(0o600)).unwrap();
                recover_stale_standalone_audit_tx(&tx_path, dir.path(), &enc_path, &key_path, None)
                    .expect("retry recovery after fixing permissions must succeed");
                assert!(!tx_path.exists());
                assert!(!staged_key_path.exists());
            }
        }

        // --------------------------------------------------------------------
        // 5. [R15-M8 + R15-M9] Trusted descriptor walk validates ancestors and
        //    intermediate symlinks BEFORE creating missing directories, AND
        //    `stage_private_temp_file` durably fsyncs every created ancestor!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            use std::sync::atomic::Ordering;

            let dir = TestTempDir::new("r15-m8-m9-trusted-mkdir-and-fsync");
            let untrusted = dir.path().join("world-writable-nonsticky");
            fs::create_dir(&untrusted).unwrap();
            fs::set_permissions(&untrusted, fs::Permissions::from_mode(0o777)).unwrap();
            let link_to_untrusted = dir.path().join("sym-to-untrusted");
            std::os::unix::fs::symlink(&untrusted, &link_to_untrusted).unwrap();

            // [R15-M8] Neither `create_dir_all_private_durable` nor `stage_private_temp_file`
            // may create ANY missing descendant beneath an untrusted directory (directly or via
            // intermediate symlink)!
            let redirect_dir = link_to_untrusted.join("must-not-be-created-a").join("child-b");
            let err_mkdir = create_dir_all_private_durable(&redirect_dir)
                .expect_err("create_dir_all_private_durable MUST reject untrusted symlink target");
            assert!(format!("{err_mkdir:#}").contains("untrusted/replaceable"));
            assert!(
                !untrusted.join("must-not-be-created-a").exists(),
                "create_dir_all_private_durable MUST NOT create directories at redirected untrusted location"
            );

            let redirect_file = link_to_untrusted
                .join("must-not-be-created-file-dir")
                .join("out.json");
            let err_stage = write_private_file_atomic(&redirect_file, b"secret")
                .expect_err("stage_private_temp_file MUST reject untrusted ancestor before mkdir");
            assert!(format!("{err_stage:#}").contains("untrusted/replaceable"));
            assert!(
                !untrusted.join("must-not-be-created-file-dir").exists(),
                "stage_private_temp_file MUST NOT create missing directories beneath untrusted ancestor"
            );

            // Reset permissions so TestTempDir cleanup succeeds cleanly.
            fs::set_permissions(&untrusted, fs::Permissions::from_mode(0o700)).unwrap();

            // [R15-M9] `stage_private_temp_file` / `write_private_file_atomic` durably creates
            // nested missing ancestor directories with 0o700 AND fsyncs each containing parent!
            let nested_p1 = dir.path().join("reveal-lvl1");
            let nested_p2 = nested_p1.join("reveal-lvl2");
            let reveal_out = nested_p2.join("selective-reveal.json");
            let before_fsyncs = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
            TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
                let mut h = hook.borrow_mut();
                h.fail_on_path = None;
                h.synced_paths.clear();
            });
            write_private_file_atomic(&reveal_out, b"{\"revealed\":true}\n")
                .expect("write_private_file_atomic into nested missing dirs must succeed durably");
            let after_fsyncs = SUMMARY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
            assert!(
                after_fsyncs.saturating_sub(before_fsyncs) >= 2,
                "stage_private_temp_file MUST fsync containing parent for each created ancestor (got {})",
                after_fsyncs.saturating_sub(before_fsyncs)
            );
            assert_eq!(fs::metadata(&nested_p1).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(fs::metadata(&nested_p2).unwrap().permissions().mode() & 0o777, 0o700);
            let canon_root = fs::canonicalize(dir.path()).unwrap();
            let canon_p1 = fs::canonicalize(&nested_p1).unwrap();
            let canon_p2 = fs::canonicalize(&nested_p2).unwrap();
            TEST_SUMMARY_DIR_FSYNC_HOOK.with(|hook| {
                let synced = &hook.borrow().synced_paths;
                assert!(synced.iter().any(|p| p == &canon_root));
                assert!(synced.iter().any(|p| p == &canon_p1));
                assert!(synced.iter().any(|p| p == &canon_p2));
            });
        }

        // --------------------------------------------------------------------
        // 6. [R15-M10] Linux ZFS case-sensitivity detection MUST NOT assume
        //    case-sensitivity solely from absent `FS_CASEFOLD_FL`!
        // --------------------------------------------------------------------
        {
            const ZFS_MAGIC: i64 = 0x2FC1_2FC1;
            const EXT4_MAGIC: i64 = 0x0000_EF53;
            const FS_CASEFOLD_FL: u32 = 0x4000_0000;

            assert!(linux_fs_type_may_be_case_insensitive_without_casefold_flag(ZFS_MAGIC));
            assert!(!linux_fs_type_may_be_case_insensitive_without_casefold_flag(EXT4_MAGIC));

            // ext4 without FS_CASEFOLD_FL -> case-sensitive; with FS_CASEFOLD_FL -> insensitive.
            assert!(linux_dir_is_case_sensitive_from_metadata(Some(EXT4_MAGIC), Some(0), None));
            assert!(!linux_dir_is_case_sensitive_from_metadata(
                Some(EXT4_MAGIC),
                Some(FS_CASEFOLD_FL),
                None
            ));
            // ZFS without FS_CASEFOLD_FL MUST NOT assume case-sensitive unless live probe proves it!
            assert!(
                !linux_dir_is_case_sensitive_from_metadata(Some(ZFS_MAGIC), Some(0), None),
                "Linux ZFS with unknown dataset casesensitivity MUST default conservatively to case-insensitive"
            );
            assert!(!linux_dir_is_case_sensitive_from_metadata(
                Some(ZFS_MAGIC),
                Some(0),
                Some(false)
            ));
            assert!(linux_dir_is_case_sensitive_from_metadata(
                Some(ZFS_MAGIC),
                Some(0),
                Some(true)
            ));
            // Missing `statfs` f_type fails conservatively to case-insensitive.
            assert!(!linux_dir_is_case_sensitive_from_metadata(None, Some(0), None));

            #[cfg(unix)]
            {
                use std::os::fd::AsRawFd as _;
                let probe_dir = TestTempDir::new("r15-m10-zfs-live-probe");
                let df = fs::File::open(probe_dir.path()).unwrap();
                assert_eq!(
                    probe_dir_fd_case_sensitivity(df.as_raw_fd()),
                    None,
                    "empty directory probe must return None (triggering conservative false on ZFS)"
                );
                fs::write(probe_dir.path().join("sample.json"), b"{}").unwrap();
                assert_eq!(
                    probe_dir_fd_case_sensitivity(df.as_raw_fd()),
                    Some(dir_is_case_sensitive(probe_dir.path())),
                    "live directory probe must agree with volume case sensitivity when entries exist"
                );
            }

            // Simulated case-insensitive Linux ZFS (`TEST_CASE_SENSITIVE_OVERRIDE = Some(false)`):
            // uppercase `.JSON` alias resolves `.sample.gen.json` and returns live v2 receipt
            // instead of falling back to a stale compatibility receipt!
            let zfs_dir = TestTempDir::new("r15-m10-zfs-upper-alias");
            let sum_lower = zfs_dir.path().join("sample.json");
            let sum_upper = zfs_dir.path().join("sample.JSON");
            let enc_path = zfs_dir.path().join("sample.audit.enc");
            let key_path = zfs_dir.path().join("sample.audit.key");
            let valid_key =
                b"1111111111111111111111111111111111111111111111111111111111111111\n";
            persist_summary_and_audit_bundle_atomic(
                zfs_dir.path(),
                &sum_lower,
                &enc_path,
                &key_path,
                b"{\"gen\":2}\n",
                b"v2-enc",
                valid_key,
            )
            .unwrap();
            // Overwrite compatibility top-level file with stale v1 bytes (simulating manifest ahead).
            write_private_file_atomic(&sum_lower, b"{\"gen\":1,\"stale\":true}\n").unwrap();

            struct CaseOverrideGuard;
            impl Drop for CaseOverrideGuard {
                fn drop(&mut self) {
                    TEST_CASE_SENSITIVE_OVERRIDE.set(None);
                }
            }
            let _cs_guard = CaseOverrideGuard;
            TEST_CASE_SENSITIVE_OVERRIDE.set(Some(false));

            assert_eq!(bundle_manifest_stem(&sum_upper).unwrap(), "sample");
            let (_, receipt_bytes) = read_verified_summary_receipt(&sum_upper)
                .expect("case-insensitive ZFS uppercase .JSON alias must resolve live manifest");
            assert_eq!(
                receipt_bytes, b"{\"gen\":2}\n",
                "uppercase .JSON alias MUST read live v2 generation, NEVER stale v1 compatibility receipt"
            );
        }

        // --------------------------------------------------------------------
        // 7. [R15-L2] Reject directory-form suffixes (`/`, `/.`, `/..`, `/./`)
        //    BEFORE extracting normalized basename!
        // --------------------------------------------------------------------
        {
            let dir = TestTempDir::new("r15-l2-dir-form-suffix");
            for suffix in ["out/", "out/.", "out/..", "out/./", "."] {
                let raw_path = PathBuf::from(format!("{}/{}", dir.path().display(), suffix));
                assert!(
                    path_has_directory_form_suffix(&raw_path),
                    "expected directory-form suffix detection for {raw_path:?}"
                );
                let err = write_private_file_atomic(&raw_path, b"payload")
                    .expect_err(&format!("directory-form path {raw_path:?} MUST be rejected"));
                assert!(
                    format!("{err:#}").contains("directory-form"),
                    "unexpected error for {raw_path:?}: {err:#}"
                );
            }
            assert!(
                !dir.path().join("out").exists(),
                "rejected directory-form paths MUST NOT create regular file `out`"
            );
        }

        // --------------------------------------------------------------------
        // 8. [R15-L3] `acquire_bundle_flock_shared` uses `O_NONBLOCK` so a FIFO
        //    cannot hang a receipt reader!
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt as _;
            let dir = TestTempDir::new("r15-l3-fifo-nonblock");
            let fifo_path = dir.path().join(".conn.gen.lock");
            let c_fifo = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
            let err = acquire_bundle_flock_shared(&fifo_path, false)
                .expect_err("FIFO lock target MUST be rejected immediately without blocking");
            assert!(format!("{err:#}").contains("non-regular file"));
            // Also directly verify `O_RDONLY | O_NOFOLLOW | O_NONBLOCK` on a FIFO returns
            // immediately with a non-regular descriptor (never hanging waiting for a writer!).
            let fd = unsafe {
                libc::open(
                    c_fifo.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            assert!(fd >= 0, "O_NONBLOCK read open on FIFO must return immediately");
            let f = unsafe {
                use std::os::fd::FromRawFd as _;
                fs::File::from_raw_fd(fd)
            };
            assert!(!f.metadata().unwrap().file_type().is_file());
        }

        // --------------------------------------------------------------------
        // 9. [R15 ACL endianness] Linux POSIX ACL xattr parser strictly parses
        //    little-endian header/entries (rejecting big-endian version 2).
        // --------------------------------------------------------------------
        {
            let mut be_version_acl = Vec::new();
            be_version_acl.extend_from_slice(&2u32.to_be_bytes());
            be_version_acl.extend_from_slice(&0x01u16.to_le_bytes()); // ACL_USER_OBJ
            be_version_acl.extend_from_slice(&0x07u16.to_le_bytes());
            be_version_acl.extend_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                linux_posix_acl_grants_non_owner_write(&be_version_acl),
                "big-endian ACL version header must fail closed"
            );
        }
    }

    #[test]
    fn verify_review_tools_sha384_invariants() {
        let kp = PqDualKeypair::generate().unwrap();
        let vk = kp.verifying_key();
        let digest = crate::review_tools::compute_review_tools_sha384(&[]);

        // Valid paper-review-v3 summary with review_tools_sha384 passes
        let mut p = make_sample_summary(
            2,
            sha384_bytes(b"root"),
            Some("paper"),
            Some("report"),
        );
        p.assurance_tier = AssuranceTier::ApiProvenance;
        p.task_id = Some(format!("paper-review-v3:{}", "a".repeat(32)));
        p.tool_calls_seen = Some(false);
        p.review_tools_sha384 = Some(digest.clone());
        let signed = SignedSummaryReceipt::sign(p.clone(), &kp).unwrap();
        signed.verify(Some(&vk)).expect("valid review-tools summary");

        // Missing review_tools_sha384 for paper-review-v3 fails
        let mut missing = p.clone();
        missing.review_tools_sha384 = None;
        let signed_missing = SignedSummaryReceipt::sign(missing, &kp).unwrap();
        assert!(signed_missing.verify(Some(&vk)).is_err());

        // Unexpected review_tools_sha384 on non-review task fails
        let mut wrong_task = p.clone();
        wrong_task.task_id = Some("other-task".into());
        let signed_wrong = SignedSummaryReceipt::sign(wrong_task, &kp).unwrap();
        assert!(signed_wrong.verify(Some(&vk)).is_err());

        // tool_calls_seen == Some(true) with review_tools_sha384 fails
        let mut bad_tools = p.clone();
        bad_tools.tools_seen = Some(true);
        bad_tools.tool_calls_seen = Some(true);
        let signed_bad = SignedSummaryReceipt::sign(bad_tools, &kp).unwrap();
        assert!(signed_bad.verify(Some(&vk)).is_err());
    }
}
