//! The reduction pipeline. See docs/SPEC.md, section "reduce".
use crate::Config;
use crate::score::Scorer;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Reduced {
    pub text: String,
    pub reduced: bool,
    pub kept_tokens: usize,
    pub total_tokens: usize,
    pub stored: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub enum Source {
    /// Command output or web page: cleaned, line numbers refer to the stored full text.
    Output,
    /// A file read: line numbers refer to the file itself, starting at `start_line`.
    File { path: PathBuf, start_line: usize },
}

pub fn reduce(raw: &str, query: &str, source: &Source, cfg: &Config, scorer: &dyn Scorer) -> anyhow::Result<Reduced> {
    let _ = (raw, query, source, cfg, scorer);
    todo!()
}
