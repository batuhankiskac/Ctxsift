//! Relevance scoring. See docs/SPEC.md, section "score".

pub trait Scorer {
    /// One score per document, same order as `docs`. Higher means more relevant.
    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>>;
}

/// BM25 over identifier-aware tokens. No model, always available.
pub struct LexicalScorer;

impl Scorer for LexicalScorer {
    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        let _ = (query, docs);
        todo!()
    }
}

/// Client for a llama.cpp-compatible `/v1/rerank` endpoint.
pub struct RerankClient {
    pub url: String,
    pub model: Option<String>,
    pub timeout_secs: u64,
}

impl Scorer for RerankClient {
    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        let _ = (query, docs);
        todo!()
    }
}

/// Splits text into lowercase search tokens (see SPEC). Public so tests and other modules can use it.
pub fn tokenize(text: &str) -> Vec<String> {
    let _ = text;
    todo!()
}
