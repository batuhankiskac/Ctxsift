//! Full-text storage. See docs/SPEC.md, section "store".
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use sha2::{Digest, Sha256};

/// Hex characters of the content hash used as the file name.
const NAME_LEN: usize = 16;

pub fn save(dir: &Path, cleaned: &str, raw: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;

    let name = hash_name(raw);
    let cleaned_path = dir.join(format!("{name}.txt"));
    fs::write(&cleaned_path, cleaned)?;
    if raw != cleaned {
        fs::write(dir.join(format!("{name}.raw.txt")), raw)?;
    }
    Ok(cleaned_path)
}

/// First 16 hex characters of the SHA-256 of `raw`.
fn hash_name(raw: &str) -> String {
    let digest = Sha256::digest(raw.as_bytes());
    hex::encode(&digest[..]).chars().take(NAME_LEN).collect()
}

pub fn prune(dir: &Path, max_files: usize) -> io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };

    let mut files: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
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
        files.push((modified, entry.path()));
    }

    if files.len() <= max_files {
        return Ok(());
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    let excess = files.len() - max_files;
    for (_, path) in files.iter().take(excess) {
        remove_if_exists(path)?;
        remove_if_exists(&path.with_extension("raw.txt"))?;
    }
    Ok(())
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
        assert_eq!(fs::read_to_string(path.with_extension("raw.txt")).unwrap(), RAW);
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

        assert!(!path.with_extension("raw.txt").exists());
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

        prune(dir.path(), 2).unwrap();

        assert!(!paths[0].exists());
        assert!(!paths[0].with_extension("raw.txt").exists());
        assert!(paths[1].exists());
        assert!(paths[1].with_extension("raw.txt").exists());
        assert!(paths[2].exists());
        assert!(paths[2].with_extension("raw.txt").exists());
    }

    #[test]
    fn prune_ignores_raw_files_when_counting() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), "c0", "r0").unwrap();
        save(dir.path(), "c1", "r1").unwrap();

        prune(dir.path(), 2).unwrap();

        assert_eq!(stored_files(dir.path()).len(), 4);
    }

    #[test]
    fn prune_missing_dir_is_ok() {
        let dir = tempfile::tempdir().unwrap();
        prune(&dir.path().join("does-not-exist"), 5).unwrap();
    }

    #[test]
    fn prune_keeps_everything_below_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), "c", "r").unwrap();
        prune(dir.path(), 10).unwrap();

        assert_eq!(stored_files(dir.path()).len(), 2);
    }
}
