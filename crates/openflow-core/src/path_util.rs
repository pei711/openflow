use sha2::{Digest, Sha256};
use std::io;
use std::path::{Component, Path, PathBuf};

/// Strip Windows extended-length verbatim prefixes (`\\?\` or `\\?\UNC\`)
/// returned by `std::fs::canonicalize` so paths work consistently with git,
/// comparisons, and cross-platform JSON payloads.
pub fn strip_verbatim(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path
    }
}

/// Canonicalize an existing directory or file and strip Windows verbatim prefix.
pub fn canonicalize_clean(path: &Path) -> io::Result<PathBuf> {
    std::fs::canonicalize(path).map(strip_verbatim)
}

/// Compute lowercase hex SHA-256 of UTF-8 text.
pub fn sha256_text(text: &str) -> String {
    sha256_bytes(text.as_bytes())
}

/// Compute lowercase hex SHA-256 of arbitrary bytes.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Normalize a path relative to `workspace_root` using forward slashes.
/// Rejects empty paths, absolute paths outside `workspace_root`, and `..` escapes.
pub fn normalize_rel(file_path: &Path, workspace_root: &Path) -> io::Result<String> {
    let root = canonicalize_clean(workspace_root).unwrap_or_else(|_| strip_verbatim(workspace_root.to_path_buf()));

    let joined = if file_path.is_absolute() {
        strip_verbatim(file_path.to_path_buf())
    } else {
        root.join(file_path)
    };

    let lexical = normalize_lexical(&joined);
    let root_norm = normalize_lexical(&root);

    let rel = lexical.strip_prefix(&root_norm).map_err(|_| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("path escapes workspace root: {}", file_path.display()),
        )
    })?;

    let rel_str = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(os) => Some(os.to_string_lossy().to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");

    if rel_str.is_empty() {
        return Ok(".".to_string());
    }
    Ok(rel_str)
}

/// Resolve a path against `workspace_root` and verify strict containment,
/// including symlink resolution when the target or an existing ancestor exists.
pub fn resolve_contained(workspace_root: &Path, target: &Path) -> io::Result<(PathBuf, String)> {
    let root = canonicalize_clean(workspace_root)?;
    let rel = normalize_rel(target, &root)?;
    let candidate = if rel == "." {
        root.clone()
    } else {
        root.join(&rel)
    };

    // Walk up to the deepest existing ancestor to catch symlink escapes even for
    // not-yet-created files.
    let mut probe = candidate.as_path();
    while !probe.exists() {
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    if probe.exists() {
        let canonical_probe = canonicalize_clean(probe)?;
        if !canonical_probe.starts_with(&root) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("symlink escape outside workspace: {}", target.display()),
            ));
        }
    }

    if !normalize_lexical(&candidate).starts_with(&root) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("path escapes workspace root: {}", target.display()),
        ));
    }

    Ok((candidate, rel))
}

/// Pure lexical normalization resolving `.` and `..` without touching disk.
pub fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Atomically write bytes to `target` via sibling temp file + rename.
pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.{}.{}.tmp",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file"),
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = target.with_file_name(tmp_name);
    std::fs::write(&tmp_path, bytes)?;
    if let Err(err) = std::fs::rename(&tmp_path, target) {
        // On Windows, rename over an existing file can occasionally fail under antivirus/indexing;
        // clean up best-effort and surface error.
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_windows_verbatim_prefix() {
        let p = PathBuf::from(r"\\?\C:\Users\demo\repo");
        assert_eq!(strip_verbatim(p), PathBuf::from(r"C:\Users\demo\repo"));
        let unc = PathBuf::from(r"\\?\UNC\server\share\repo");
        assert_eq!(strip_verbatim(unc), PathBuf::from(r"\\server\share\repo"));
    }

    #[test]
    fn rejects_parent_traversal_escape() {
        let dir = tempfile::tempdir().unwrap();
        let err = resolve_contained(dir.path(), Path::new("../../etc/passwd")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn normalizes_nested_relative_paths() {
        let dir = tempfile::tempdir().unwrap();
        let (_full, rel) = resolve_contained(dir.path(), Path::new("src\\mod\\..\\lib.rs")).unwrap();
        assert_eq!(rel, "src/lib.rs");
    }
}
