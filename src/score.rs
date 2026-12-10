//! Relevance scoring. See docs/SPEC.md, section "score".
use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::Context;

/// BM25 term saturation.
const K1: f64 = 1.2;
/// BM25 length normalisation.
const B: f64 = 0.75;
/// Documents per rerank request.
const MAX_BATCH: usize = 64;

pub trait Scorer {
    /// One score per document, same order as `docs`. Higher means more relevant.
    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>>;
    /// True for the built-in lexical scorer (no model, no prefilter needed).
    fn is_lexical(&self) -> bool {
        false
    }
}

/// BM25 over identifier-aware tokens. No model, always available.
pub struct LexicalScorer;

impl Scorer for LexicalScorer {
    fn is_lexical(&self) -> bool {
        true
    }

    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        let n = docs.len();
        let mut scores = vec![0.0f32; n];
        if n == 0 {
            return Ok(scores);
        }

        // Distinct query terms, in the order they first appear.
        let mut seen: HashSet<String> = HashSet::new();
        let mut terms: Vec<String> = Vec::new();
        for token in tokenize(query) {
            if seen.insert(token.clone()) {
                terms.push(token);
            }
        }
        if terms.is_empty() {
            return Ok(scores);
        }

        let doc_tokens: Vec<Vec<String>> = docs.iter().map(|doc| tokenize(doc)).collect();
        let doc_lens: Vec<usize> = doc_tokens.iter().map(|toks| toks.len()).collect();
        let total_len: usize = doc_lens.iter().sum();
        let avgdl = if total_len == 0 {
            1.0
        } else {
            total_len as f64 / n as f64
        };

        let idf: Vec<f64> = terms
            .iter()
            .map(|term| {
                let df = doc_tokens
                    .iter()
                    .filter(|toks| toks.iter().any(|token| token == term))
                    .count() as f64;
                (1.0 + (n as f64 - df + 0.5) / (df + 0.5)).ln()
            })
            .collect();

        for (i, toks) in doc_tokens.iter().enumerate() {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for token in toks {
                *tf.entry(token.as_str()).or_insert(0) += 1;
            }
            let dl = doc_lens[i] as f64;
            let norm = K1 * (1.0 - B + B * dl / avgdl);
            let mut total = 0.0f64;
            for (term, idf) in terms.iter().zip(idf.iter()) {
                let freq = match tf.get(term.as_str()) {
                    Some(&count) => count as f64,
                    None => continue,
                };
                total += *idf * (freq * (K1 + 1.0)) / (freq + norm);
            }
            scores[i] = total as f32;
        }

        Ok(scores)
    }
}

/// Client for a llama.cpp-compatible `/v1/rerank` endpoint.
pub struct RerankClient {
    pub url: String,
    pub model: Option<String>,
    pub timeout_secs: u64,
}

#[derive(serde::Deserialize)]
struct RerankResponse {
    results: Vec<RerankResult>,
}

#[derive(serde::Deserialize)]
struct RerankResult {
    index: usize,
    relevance_score: f32,
}

impl Scorer for RerankClient {
    fn score(&self, query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let endpoint = format!("{}/v1/rerank", self.url.trim_end_matches('/'));
        let timeout = (self.timeout_secs > 0).then(|| Duration::from_secs(self.timeout_secs));
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(timeout)
            .build()
            .into();

        let mut scores = vec![0.0f32; docs.len()];
        for (batch_index, batch) in docs.chunks(MAX_BATCH).enumerate() {
            let offset = batch_index * MAX_BATCH;

            let mut payload = serde_json::json!({
                "query": query,
                "documents": batch,
                "top_n": batch.len(),
            });
            if let Some(model) = &self.model {
                if let Some(object) = payload.as_object_mut() {
                    object.insert("model".to_string(), serde_json::Value::from(model.as_str()));
                }
            }

            let mut response = agent
                .post(&endpoint)
                .send_json(&payload)
                .with_context(|| format!("rerank request to {endpoint} failed"))?;
            let body: RerankResponse = response
                .body_mut()
                .read_json::<RerankResponse>()
                .with_context(|| format!("rerank response from {endpoint} is not valid JSON"))?;

            let mut scored = vec![false; batch.len()];
            for result in body.results {
                if result.index >= batch.len() {
                    anyhow::bail!(
                        "rerank response index {} is out of range for a batch of {}",
                        result.index,
                        batch.len()
                    );
                }
                scores[offset + result.index] = result.relevance_score;
                scored[result.index] = true;
            }
            if let Some(missing) = scored.iter().position(|&present| !present) {
                anyhow::bail!("rerank response is missing a score for document {missing}");
            }
        }

        Ok(scores)
    }
}

/// Splits text into lowercase search tokens (see SPEC). Public so tests and other modules can use it.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut run: Vec<char> = Vec::new();
    for c in text.chars() {
        if !c.is_alphanumeric() {
            finish_run(&mut run, &mut tokens);
            continue;
        }
        if let Some(&prev) = run.last() {
            if split_point(prev, c) {
                finish_run(&mut run, &mut tokens);
            }
        }
        run.push(c);
    }
    finish_run(&mut run, &mut tokens);
    tokens
}

/// True when a token boundary sits between two adjacent characters of one run.
fn split_point(prev: char, next: char) -> bool {
    (prev.is_lowercase() && next.is_uppercase()) || prev.is_alphabetic() != next.is_alphabetic()
}

fn finish_run(run: &mut Vec<char>, tokens: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    let token: String = run.iter().copied().collect::<String>().to_lowercase();
    run.clear();
    if token.chars().count() > 1 {
        tokens.push(token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn tokenize_splits_identifiers() {
        assert_eq!(tokenize("parseHttpRequest"), strings(&["parse", "http", "request"]));
        assert_eq!(tokenize("getURL"), strings(&["get", "url"]));
        assert_eq!(tokenize("snake_case.name/path:field"), strings(&["snake", "case", "name", "path", "field"]));
    }

    #[test]
    fn tokenize_splits_letters_and_digits() {
        assert_eq!(tokenize("utf8Decode"), strings(&["utf", "decode"]));
        assert_eq!(tokenize("HTTP2Server"), strings(&["http", "server"]));
        assert!(tokenize("v1.2.3").is_empty());
    }

    #[test]
    fn tokenize_lowercases_and_drops_single_chars() {
        assert_eq!(tokenize("A b Cd"), strings(&["cd"]));
        assert_eq!(tokenize("error error"), strings(&["error", "error"]));
        assert!(tokenize("   \n\t  ").is_empty());
        assert!(tokenize("").is_empty());
    }

    #[test]
    fn lexical_prefers_documents_with_query_terms() {
        let docs = ["the connection failed loudly", "unrelated content here"];
        let scores = LexicalScorer.score("failed", &docs).unwrap();
        assert_eq!(scores.len(), 2);
        assert!(scores[0] > scores[1]);
        assert_eq!(scores[1], 0.0);
        assert!(scores.iter().all(|score| score.is_finite()));
    }

    #[test]
    fn lexical_rare_terms_weigh_more() {
        let docs = ["alpha beta", "alpha", "gamma"];
        let scores = LexicalScorer.score("alpha beta", &docs).unwrap();
        assert!(scores[0] > scores[1]);
        assert!(scores[1] > scores[2]);
        assert_eq!(scores[2], 0.0);
    }

    #[test]
    fn lexical_empty_inputs_score_zero() {
        assert_eq!(LexicalScorer.score("", &["a b c"]).unwrap(), vec![0.0]);
        assert_eq!(LexicalScorer.score("   ", &["a b c", "d"]).unwrap(), vec![0.0, 0.0]);
        let no_docs: [&str; 0] = [];
        assert!(LexicalScorer.score("query", &no_docs).unwrap().is_empty());
        assert_eq!(LexicalScorer.score("query", &[""]).unwrap(), vec![0.0]);
    }

    #[test]
    fn rerank_without_documents_returns_no_scores() {
        let client = RerankClient {
            url: "http://127.0.0.1:1/".to_string(),
            model: Some("test-model".to_string()),
            timeout_secs: 1,
        };
        assert!(client.score("anything", &[]).unwrap().is_empty());
    }
}
