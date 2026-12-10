use std::path::PathBuf;

/// A run of consecutive lines. Line numbers are 1-based and inclusive.
/// `text` is the lines joined with '\n', without a trailing newline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
}

/// Rough token estimate used for sizing only: ceil(chars / 4).
pub fn est_tokens(s: &str) -> usize {
    s.chars().count().div_ceil(4)
}

#[derive(Debug, Clone)]
pub struct Config {
    /// Outputs smaller than this (estimated tokens) pass through untouched.
    pub threshold_tokens: usize,
    /// Token budget for the selected chunks.
    pub budget_tokens: usize,
    /// Target chunk size in estimated tokens.
    pub chunk_tokens: usize,
    /// Base URL of a llama.cpp-compatible rerank server, e.g. http://127.0.0.1:8090
    pub rerank_url: Option<String>,
    pub rerank_model: Option<String>,
    /// With a model scorer, at most this many chunks (lexical top-N) are sent to the model.
    pub rerank_max_docs: usize,
    /// Inputs larger than this many bytes pass through untouched.
    pub max_input_bytes: usize,
    /// Where full texts are stored.
    pub store_dir: PathBuf,
}

impl Default for Config {
    fn default() -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        Config {
            threshold_tokens: 3000,
            budget_tokens: 1500,
            chunk_tokens: 200,
            rerank_url: None,
            rerank_model: None,
            rerank_max_docs: 48,
            max_input_bytes: 8 * 1024 * 1024,
            store_dir: home.join(".cache").join("ctxsift").join("raw"),
        }
    }
}

impl Config {
    /// Default config overridden by CTXSIFT_THRESHOLD, CTXSIFT_BUDGET, CTXSIFT_CHUNK,
    /// CTXSIFT_RERANK_MAX_DOCS,
    /// CTXSIFT_RERANK_URL, CTXSIFT_RERANK_MODEL, CTXSIFT_STORE_DIR. Unparsable numbers are ignored.
    pub fn from_env() -> Self {
        let mut c = Config::default();
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
        if let Some(v) = num("CTXSIFT_THRESHOLD") { c.threshold_tokens = v; }
        if let Some(v) = num("CTXSIFT_BUDGET") { c.budget_tokens = v; }
        if let Some(v) = num("CTXSIFT_CHUNK") { c.chunk_tokens = v.max(1); }
        if let Some(v) = num("CTXSIFT_MAX_INPUT_BYTES") { c.max_input_bytes = v; }
        if let Some(v) = num("CTXSIFT_RERANK_MAX_DOCS") { c.rerank_max_docs = v.max(1); }
        if let Ok(v) = std::env::var("CTXSIFT_RERANK_URL") { if !v.trim().is_empty() { c.rerank_url = Some(v.trim().to_string()); } }
        if let Ok(v) = std::env::var("CTXSIFT_RERANK_MODEL") { if !v.trim().is_empty() { c.rerank_model = Some(v.trim().to_string()); } }
        if let Ok(v) = std::env::var("CTXSIFT_STORE_DIR") { if !v.trim().is_empty() { c.store_dir = PathBuf::from(v); } }
        c
    }
}
