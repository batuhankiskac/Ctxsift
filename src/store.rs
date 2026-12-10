//! Full-text storage. See docs/SPEC.md, section "store".
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use sha2::{Digest, Sha256};

/// Hex characters of the content hash used as the file name.
const NAME_LEN: usize = 16;
/// Tries at finding an unused temporary name before giving up.
const TEMP_ATTEMPTS: usize = 16;
/// Distinguishes the temporary files of one process.
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn save(dir: &Path, cleaned: &str, raw: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;

    let name = hash_name(raw);
    let cleaned_path = dir.join(format!("{name}.txt"));
    write_atomic(dir, &cleaned_path, cleaned)?;
    if raw != cleaned {
        write_atomic(dir, &dir.join(format!("{name}.raw.txt")), raw)?;
    }
    Ok(cleaned_path)
}

/// First 16 hex characters of the SHA-256 of `raw`.
fn hash_name(raw: &str) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    hex::encode(&digest[..]).chars().take(NAME_LEN).collect()
}

/// Writes `contents` to a temporary file in `dir`, then renames it onto `target`:
/// a reader never sees a partial file, and a symlink at `target` is replaced, not followed.
fn write_atomic(dir: &Path, target: &Path, contents: &str) -> io::Result<()> {
    let base = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ctxsift".to_string());

    for _ in 0..TEMP_ATTEMPTS {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".{base}.{}.{seq}.tmp", std::process::id()));
        let mut file = match fs::OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        };

        let written = file.write_all(contents.as_bytes());
        drop(file);
        if let Err(err) = written {
            let _ = fs::remove_file(&temp);
            return Err(err);
        }

        return match fs::rename(&temp, target) {
            Ok(()) => Ok(()),
            Err(err) => {
                let _ = fs::remove_file(&temp);
                Err(err)
            }
        };
    }

    Err(io::Error::other("cannot create a unique temporary file in the store"))
}

pub fn prune(dir: &Path, max_files: usize, keep: Option<&Path>) -> io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };

    let mut files: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy().into_owned();
        if !name.ends_with(".txt") || name.ends_with(".raw.txt") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        files.push((modified, name, entry.path()));
    }

    if files.len() <= max_files {
        return Ok(());
    }

    // The kept file still counts towards `max_files`; it is only never deleted.
    let mut excess = files.len() - max_files;
    files.retain(|(_, _, path)| !is_kept(path, keep));
    // Oldest first, ties broken by file name.
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for (_, _, path) in &files {
        if excess == 0 {
            break;
        }
        remove_if_exists(path)?;
        remove_if_exists(&raw_sibling(path))?;
        excess -= 1;
    }
    Ok(())
}

/// True for the file `keep` points at, in any spelling of the store directory.
fn is_kept(path: &Path, keep: Option<&Path>) -> bool {
    let Some(keep) = keep else {
        return false;
    };
    if path == keep {
        return true;
    }
    match (path.file_name(), keep.file_name()) {
        (Some(name), Some(kept)) => name == kept,
        _ => false,
    }
}

/// `{name}.txt` → `{name}.raw.txt`.
fn raw_sibling(path: &Path) -> PathBuf {
    path.with_extension("raw.txt")
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const CLEANED: &str = "line one\nline two";
    const RAW: &str = "line one\n\n\nline two";

    fn stored_files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn save_writes_cleaned_and_raw() {
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), CLEANED, RAW).unwrap();

        assert_eq!(path.file_name().unwrap().to_string_lossy().chars().count(), 20);
        assert!(path.to_string_lossy().ends_with(".txt"));
        assert_eq!(fs::read_to_string(&path).unwrap(), CLEANED);
        assert_eq!(fs::read_to_string(raw_sibling(&path)).unwrap(), RAW);
    }

    #[test]
    fn save_leaves_no_temporary_files_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), CLEANED, RAW).unwrap();

        let names = stored_files(dir.path());
        assert!(
            names.iter().all(|name| !name.ends_with(".tmp")),
            "temporaries are renamed away, got {names:?}"
        );
        assert_eq!(names.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn save_replaces_a_symlink_instead_of_writing_through_it() {
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.txt");
        fs::write(&victim, "keep me").unwrap();

        let target = dir.path().join(format!("{}.txt", hash_name(RAW)));
        std::os::unix::fs::symlink(&victim, &target).unwrap();

        let path = save(dir.path(), CLEANED, RAW).unwrap();

        assert_eq!(path, target);
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep me", "the symlink target is untouched");
        assert!(
            !fs::symlink_metadata(&path).unwrap().file_type().is_symlink(),
            "the link itself is replaced by a regular file"
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), CLEANED);
    }

    #[test]
    fn save_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let first = save(dir.path(), CLEANED, RAW).unwrap();
        let second = save(dir.path(), CLEANED, RAW).unwrap();

        assert_eq!(first, second);
        assert_eq!(fs::read_to_string(&first).unwrap(), CLEANED);
        assert_eq!(stored_files(dir.path()).len(), 2);
    }

    #[test]
    fn save_skips_raw_when_full_text_is_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), RAW, RAW).unwrap();

        assert!(!raw_sibling(&path).exists());
        assert_eq!(stored_files(dir.path()), vec![path.file_name().unwrap().to_string_lossy().into_owned()]);
    }

    #[test]
    fn save_creates_missing_directories() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a").join("b");
        let path = save(&nested, CLEANED, RAW).unwrap();

        assert!(path.exists());
    }

    #[test]
    fn same_content_gives_same_name() {
        let dir = tempfile::tempdir().unwrap();
        let first = save(dir.path(), "a", "x").unwrap();
        let second = save(dir.path(), "b", "x").unwrap();

        assert_eq!(first, second);
        assert_eq!(fs::read_to_string(&first).unwrap(), "b");
        assert_eq!(hash_name("x").len(), NAME_LEN);
        assert_ne!(hash_name("x"), hash_name("y"));
    }

    #[test]
    fn prune_drops_oldest_with_its_raw_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..3 {
            let cleaned = format!("cleaned {i}");
            let raw = format!("raw\n\n\n{i}");
            paths.push(save(dir.path(), &cleaned, &raw).unwrap());
            std::thread::sleep(Duration::from_millis(20));
        }

        prune(dir.path(), 2, None).unwrap();

        assert!(!paths[0].exists());
        assert!(!raw_sibling(&paths[0]).exists());
        assert!(paths[1].exists());
        assert!(raw_sibling(&paths[1]).exists());
        assert!(paths[2].exists());
        assert!(raw_sibling(&paths[2]).exists());
    }

    #[test]
    fn prune_never_deletes_the_kept_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..3 {
            let cleaned = format!("cleaned {i}");
            let raw = format!("raw\n\n\n{i}");
            paths.push(save(dir.path(), &cleaned, &raw).unwrap());
            std::thread::sleep(Duration::from_millis(20));
        }

        // The oldest file is kept: the next oldest goes instead.
        prune(dir.path(), 2, Some(&paths[0])).unwrap();

        assert!(paths[0].exists(), "the kept file survives");
        assert!(raw_sibling(&paths[0]).exists());
        assert!(!paths[1].exists(), "the second oldest is pruned instead");
        assert!(!raw_sibling(&paths[1]).exists());
        assert!(paths[2].exists());
    }

    #[test]
    fn prune_counts_the_kept_file_towards_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..4 {
            let cleaned = format!("cleaned {i}");
            let raw = format!("raw\n\n\n{i}");
            paths.push(save(dir.path(), &cleaned, &raw).unwrap());
            std::thread::sleep(Duration::from_millis(20));
        }

        prune(dir.path(), 2, Some(&paths[0])).unwrap();

        assert!(paths[0].exists());
        assert!(!paths[1].exists());
        assert!(!paths[2].exists());
        assert!(paths[3].exists());
        assert_eq!(stored_files(dir.path()).len(), 4, "two .txt files, each with a raw sibling");
    }

    #[test]
    fn prune_ignores_temporary_files() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), "c0", "r0").unwrap();
        fs::write(dir.path().join(".abc.txt.42.0.tmp"), "half written").unwrap();

        prune(dir.path(), 1, None).unwrap();

        assert!(dir.path().join(".abc.txt.42.0.tmp").exists(), "temporaries are not store entries");
    }

    #[test]
    fn prune_ignores_raw_files_when_counting() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), "c0", "r0").unwrap();
        save(dir.path(), "c1", "r1").unwrap();

        prune(dir.path(), 2, None).unwrap();

        assert_eq!(stored_files(dir.path()).len(), 4);
    }

    #[test]
    fn prune_missing_dir_is_ok() {
        let dir = tempfile::tempdir().unwrap();
        prune(&dir.path().join("does-not-exist"), 5, None).unwrap();
    }

    #[test]
    fn prune_keeps_everything_below_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), "c", "r").unwrap();
        prune(dir.path(), 10, Some(dir.path().join("c.txt").as_path())).unwrap();

        assert_eq!(stored_files(dir.path()).len(), 2);
    }

    #[test]
    fn prune_breaks_equal_timestamps_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let first = save(dir.path(), "cleaned one", "raw one").unwrap();
        let second = save(dir.path(), "cleaned two", "raw two").unwrap();
        let third = save(dir.path(), "cleaned three", "raw three").unwrap();

        // Same modification time for all three, so only the names can order them.
        let stamp = SystemTime::now() - Duration::from_secs(60);
        for path in [&first, &second, &third] {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(stamp)
                .unwrap();
        }

        prune(dir.path(), 2, None).unwrap();

        // The oldest (by name) goes, the two that sort after it stay.
        let mut by_name = vec![first, second, third];
        by_name.sort();
        let expected = &by_name[1..];

        let mut surviving: Vec<PathBuf> = by_name.iter().filter(|path| path.exists()).cloned().collect();
        surviving.sort();
        assert_eq!(surviving, expected, "equal timestamps are ordered by file name");
    }
}
