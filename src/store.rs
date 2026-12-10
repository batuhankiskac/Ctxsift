//! Full-text storage. See docs/SPEC.md, section "store".
use std::io;
use std::path::{Path, PathBuf};

pub fn save(dir: &Path, cleaned: &str, raw: &str) -> io::Result<PathBuf> {
    let _ = (dir, cleaned, raw);
    todo!()
}

pub fn prune(dir: &Path, max_files: usize) -> io::Result<()> {
    let _ = (dir, max_files);
    todo!()
}
