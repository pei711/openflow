//! Native, workspace-contained filesystem tools in Rust:
//! - SIMD byte-level parallel `search_files` (`memchr::memmem` + `walkdir` + scoped threads)
//! - Literal `edit_file` (never expands JS regex replacement tokens like `$'` / `$&` / `$$`)
//! - Zero-V8-heap `read_file`, `write_file`, and `list_files`

use crate::path_util::{normalize_rel, resolve_contained, strip_verbatim};
use memchr::memmem::Finder;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use walkdir::{DirEntry, WalkDir};

const MAX_SEARCH_FILE_BYTES: u64 = 512 * 1024;
const BINARY_PROBE_BYTES: usize = 4096;
const DEFAULT_MAX_MATCHES: usize = 50;

const SKIP_DIRS: &[&str] = &[
    ".git",
    ".openflow",
    ".codeflow",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    "__pycache__",
    ".venv",
    "venv",
    ".next",
    ".nuxt",
    "vendor",
];

fn should_skip_dir(entry: &DirEntry) -> bool {
    if !entry.file_type().is_dir() {
        return false;
    }
    entry
        .file_name()
        .to_str()
        .is_some_and(|name| SKIP_DIRS.contains(&name))
}

fn looks_binary(bytes: &[u8]) -> bool {
    let sample_len = bytes.len().min(BINARY_PROBE_BYTES);
    memchr::memchr(0, &bytes[..sample_len]).is_some()
}

/// Read UTF-8 file contents strictly inside `workspace`.
pub fn read_file(workspace: &Path, target: &str) -> io::Result<(String, String)> {
    let (full, rel) = resolve_contained(workspace, Path::new(target))?;
    let content = std::fs::read_to_string(&full)?;
    Ok((rel, content))
}

/// Write UTF-8 file contents strictly inside `workspace`, creating parent directories.
pub fn write_file(workspace: &Path, target: &str, content: &str) -> io::Result<String> {
    let (full, rel) = resolve_contained(workspace, Path::new(target))?;
    if let Some(parent) = full.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&full, content)?;
    Ok(rel)
}

/// Replace the first exact literal occurrence of `target` with `replacement`.
/// Never interprets `$'`, `$&`, `$$`, `` $` ``, or capture references.
pub fn edit_file(
    workspace: &Path,
    file_path: &str,
    target: &str,
    replacement: &str,
) -> io::Result<String> {
    let (full, rel) = resolve_contained(workspace, Path::new(file_path))?;
    let content = std::fs::read_to_string(&full)?;
    if target.is_empty() || !content.contains(target) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Target snippet not found in {rel}"),
        ));
    }
    let updated = content.replacen(target, replacement, 1);
    std::fs::write(&full, updated)?;
    Ok(rel)
}

/// List entries directly inside `dir` (skipping VCS/build noise directories).
pub fn list_files(workspace: &Path, dir: &str) -> io::Result<(String, Vec<String>)> {
    let (full, rel) = resolve_contained(workspace, Path::new(if dir.is_empty() { "." } else { dir }))?;
    let mut entries = Vec::new();
    for item in std::fs::read_dir(&full)? {
        let entry = item?;
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(name.as_str(), ".git" | ".openflow" | "node_modules" | "target") {
            continue;
        }
        let is_dir = entry.file_type()?.is_dir();
        entries.push(if is_dir { format!("{name}/") } else { name });
    }
    entries.sort();
    Ok((rel, entries))
}

static ACTIVE_SEARCHES: AtomicUsize = AtomicUsize::new(0);

struct ActiveSearchGuard;

impl ActiveSearchGuard {
    fn enter() -> usize {
        ACTIVE_SEARCHES.fetch_add(1, Ordering::AcqRel) + 1
    }
}

impl Drop for ActiveSearchGuard {
    fn drop(&mut self) {
        ACTIVE_SEARCHES.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Fast adaptive parallel SIMD substring search across workspace text files.
/// - Single search (`c=1`) fans out across up to 8 worker threads.
/// - Concurrent searches (`c=8/16`) automatically throttle per-search workers
///   so OS threads never oversubscribe (`active * workers <= 8`).
/// Avoids loading file contents into Node.js V8 heap and skips binary files
/// and heavy build/VCS directories.
pub fn search_files(
    workspace: &Path,
    dir: &str,
    query: &str,
    max_matches: Option<usize>,
) -> io::Result<Vec<String>> {
    if query.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "query must be non-empty",
        ));
    }
    let active_now = ActiveSearchGuard::enter();
    let _guard = ActiveSearchGuard;

    let limit = max_matches.unwrap_or(DEFAULT_MAX_MATCHES).max(1);
    let (root, _) = resolve_contained(workspace, Path::new(if dir.is_empty() { "." } else { dir }))?;
    let clean_ws = strip_verbatim(std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf()));

    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in WalkDir::new(&root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !should_skip_dir(e))
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }
        candidates.push(entry.into_path());
    }

    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let needle = query.as_bytes();
    let finder = Finder::new(needle);
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    let workers = (max_threads / active_now.max(1))
        .min(candidates.len())
        .max(1);

    // Fast path under concurrency: zero thread::scope spawn or Mutex overhead.
    if workers == 1 {
        let mut out = Vec::new();
        for path in &candidates {
            if out.len() >= limit {
                break;
            }
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if looks_binary(&bytes) {
                continue;
            }
            if finder.find(&bytes).is_some() {
                if let Ok(rel) = normalize_rel(path, &clean_ws) {
                    out.push(rel);
                }
            }
        }
        out.sort();
        out.truncate(limit);
        return Ok(out);
    }

    let match_count = AtomicUsize::new(0);
    let matches = Mutex::new(Vec::<String>::new());
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..workers {
            let candidates_ref = &candidates;
            let finder_ref = &finder;
            let count_ref = &match_count;
            let matches_ref = &matches;
            let idx_ref = &next_idx;
            let ws_ref = &clean_ws;

            s.spawn(move || loop {
                if count_ref.load(Ordering::Relaxed) >= limit {
                    break;
                }
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= candidates_ref.len() {
                    break;
                }
                let path = &candidates_ref[i];
                let bytes = match std::fs::read(path) {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                if looks_binary(&bytes) {
                    continue;
                }
                if finder_ref.find(&bytes).is_some() {
                    let prev = count_ref.fetch_add(1, Ordering::Relaxed);
                    if prev >= limit {
                        break;
                    }
                    if let Ok(rel) = normalize_rel(path, ws_ref) {
                        matches_ref.lock().unwrap().push(rel);
                    }
                }
            });
        }
    });

    let mut out = matches.into_inner().unwrap();
    out.sort();
    out.truncate(limit);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_file_treats_dollar_sequences_literally() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("template.js");
        std::fs::write(&file, "const s = 'OLD'; // tail\n").unwrap();

        let replacement = r"PRICE=$'|$&|$$|$`|$1";
        edit_file(dir.path(), "template.js", "OLD", replacement).unwrap();

        let actual = std::fs::read_to_string(&file).unwrap();
        assert_eq!(actual, format!("const s = '{replacement}'; // tail\n"));
    }

    #[test]
    fn search_files_skips_heavy_and_binary_and_respects_limit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(dir.path().join(".git/objects")).unwrap();
        std::fs::create_dir_all(dir.path().join("target/debug")).unwrap();

        std::fs::write(dir.path().join("src/a.rs"), "needle in a\n").unwrap();
        std::fs::write(dir.path().join("src/b.rs"), "needle in b\n").unwrap();
        std::fs::write(dir.path().join("src/c.rs"), "needle in c\n").unwrap();
        std::fs::write(dir.path().join("src/bin.dat"), b"\x00\x01needle\x02").unwrap();
        std::fs::write(dir.path().join("node_modules/pkg/x.js"), "needle skip\n").unwrap();
        std::fs::write(dir.path().join(".git/objects/y"), "needle skip\n").unwrap();
        std::fs::write(dir.path().join("target/debug/z"), "needle skip\n").unwrap();

        let hits = search_files(dir.path(), ".", "needle", Some(50)).unwrap();
        assert_eq!(hits, vec!["src/a.rs", "src/b.rs", "src/c.rs"]);

        let capped = search_files(dir.path(), ".", "needle", Some(2)).unwrap();
        assert_eq!(capped.len(), 2);

        let err = search_files(dir.path(), "../..", "needle", None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }
}
