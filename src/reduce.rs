//! The reduction pipeline. See docs/SPEC.md, section "reduce".
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::chunk::chunk;
use crate::clean::{Kind, clean, detect};
use crate::score::{LexicalScorer, Scorer};
use crate::select::{error_chunks, render, select};
use crate::store;
use crate::types::{Config, est_tokens};

/// Stored full texts kept before the oldest are pruned.
const PRUNE_MAX_FILES: usize = 500;
/// Below this fraction of the original size a reduction is not worth the loss.
const MIN_KEPT_RATIO: f64 = 0.8;
/// Pushes chunks that were not sent to a model scorer below every candidate.
const RERANK_BELOW: f32 = 1e6;
/// Query characters kept in the header.
const QUERY_CHARS: usize = 120;
/// Written in the header when there is no question.
const NO_QUESTION: &str = "(no question)";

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
    let total_tokens = est_tokens(raw);

    // 1. Small outputs, and inputs too large to be worth reading, pass through untouched.
    if total_tokens < cfg.threshold_tokens || raw.len() > cfg.max_input_bytes {
        return Ok(Reduced {
            text: raw.to_string(),
            reduced: false,
            kept_tokens: total_tokens,
            total_tokens,
            stored: None,
        });
    }

    // 2. Clean, store and chunk.
    let (cleaned, first_line, location, stored) = match source {
        Source::Output => {
            let cleaned = clean(raw, detect(raw), false);
            let path = store::save(&cfg.store_dir, &cleaned, raw)
                .with_context(|| format!("cannot store the full text in {}", cfg.store_dir.display()))?;
            // Pruning is housekeeping: failing to tidy the cache must not cost the reduction.
            let _ = store::prune(&cfg.store_dir, PRUNE_MAX_FILES, Some(path.as_path()));
            (cleaned, 1usize, path.clone(), Some(path))
        }
        Source::File { path, start_line } => (clean(raw, Kind::Text, true), *start_line, path.clone(), None),
    };

    let chunks = chunk(&cleaned, cfg.chunk_tokens, first_line);
    let docs: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();

    // 3. Score.
    let scores = score_chunks(&docs, query, cfg, scorer);

    // 4. Always keep the head of a command output, and everything that looks like an error.
    // A file's first chunk is usually a license or imports, so it is not forced.
    let mut always: Vec<usize> = Vec::new();
    if matches!(source, Source::Output) && !chunks.is_empty() {
        always.push(0);
    }
    always.extend(error_chunks(&chunks));
    let selected = select(&chunks, &scores, cfg.budget_tokens, &always);

    // 5. and 6. Header plus the selected lines with their line numbers.
    let total_lines = chunks.last().map_or(0, |c| c.end_line);
    let body = render(&chunks, &selected, total_lines, "");
    let kept = est_tokens(body.strip_prefix('\n').unwrap_or(&body));
    let header = header_line(kept, est_tokens(&cleaned), query, &location);
    let text = render(&chunks, &selected, total_lines, &header);

    // 7. Never hand back something that costs almost as much as the original.
    let kept_tokens = est_tokens(&text);
    if chunks.is_empty() || selected.is_empty() || kept_tokens as f64 >= MIN_KEPT_RATIO * total_tokens as f64 {
        return Ok(Reduced {
            text: raw.to_string(),
            reduced: false,
            kept_tokens: total_tokens,
            total_tokens,
            stored,
        });
    }

    Ok(Reduced {
        text,
        reduced: true,
        kept_tokens,
        total_tokens,
        stored,
    })
}

/// Scores every chunk, sending only the lexical top-N to a model scorer.
fn score_chunks(docs: &[&str], query: &str, cfg: &Config, scorer: &dyn Scorer) -> Vec<f32> {
    // A lexical scorer is its own fallback, so it is asked exactly once.
    if scorer.is_lexical() {
        return scorer.score(query, docs).unwrap_or_else(|_| vec![0.0; docs.len()]);
    }

    // Lexical scores are both the fallback and the prefilter ranking.
    let lexical = LexicalScorer.score(query, docs).unwrap_or_else(|_| vec![0.0; docs.len()]);

    if docs.len() <= cfg.rerank_max_docs {
        return scorer.score(query, docs).unwrap_or(lexical);
    }

    // Prefilter: candidates by lexical score, highest first, ties by lower index.
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| lexical[b].total_cmp(&lexical[a]).then_with(|| a.cmp(&b)));
    order.truncate(cfg.rerank_max_docs);

    let candidates: Vec<&str> = order.iter().map(|&index| docs[index]).collect();
    let model_scores = match scorer.score(query, &candidates) {
        Ok(scores) => scores,
        // A model that is down must not cost the reduction: fall back to lexical ranking.
        Err(_) => return lexical,
    };

    let mut scores = vec![0.0f32; docs.len()];
    for (index, &lexical_score) in lexical.iter().enumerate() {
        scores[index] = lexical_score - RERANK_BELOW;
    }
    for (slot, &index) in order.iter().enumerate() {
        scores[index] = match model_scores.get(slot).copied() {
            Some(score) if !score.is_nan() => score,
            _ => lexical[index],
        };
    }
    scores
}

fn header_line(kept: usize, total: usize, query: &str, location: &Path) -> String {
    format!(
        "[ctxsift: showing ~{kept} of ~{total} tokens, chosen for: \"{}\". Full text: {}. Read it with offset/limit or grep for anything not shown.]",
        header_query(query),
        location.display()
    )
}

/// The query as it appears in the header: cut to 120 characters, empty means "(no question)".
fn header_query(query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return NO_QUESTION.to_string();
    }
    let mut chars = trimmed.chars();
    let head: String = chars.by_ref().take(QUERY_CHARS).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(store_dir: &Path) -> Config {
        Config {
            threshold_tokens: 20,
            budget_tokens: 120,
            chunk_tokens: 40,
            rerank_url: None,
            rerank_model: None,
            rerank_max_docs: 48,
            max_input_bytes: 8 * 1024 * 1024,
            store_dir: store_dir.to_path_buf(),
        }
    }

    /// Roughly 2.9k tokens of ordinary log lines.
    fn log_text() -> String {
        let lines: Vec<String> = (1..=300)
            .map(|n| format!("line {n}: request {n} handled in {} ms", n * 3))
            .collect();
        lines.join("\n")
    }

    /// Scores documents containing `keyword` high and everything else low.
    struct KeywordScorer(&'static str);

    impl Scorer for KeywordScorer {
        fn score(&self, _query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
            Ok(docs
                .iter()
                .map(|doc| if doc.contains(self.0) { 10.0 } else { 0.0 })
                .collect())
        }
    }

    fn assert_rendered_shape(text: &str) {
        for line in text.lines().skip(1) {
            if line.starts_with('…') {
                continue;
            }
            let number = line.split('\t').next().unwrap_or_default();
            assert!(!number.is_empty() && number.chars().all(|c| c.is_ascii_digit()), "unexpected line: {line}");
        }
    }

    #[test]
    fn small_inputs_pass_through() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let out = reduce("short", "anything", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(!out.reduced);
        assert_eq!(out.text, "short");
        assert_eq!(out.total_tokens, 2);
        assert_eq!(out.kept_tokens, 2);
        assert!(out.stored.is_none());
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[test]
    fn oversized_inputs_pass_through() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(dir.path());
        cfg.max_input_bytes = 64;
        let raw = log_text();
        assert!(raw.len() > cfg.max_input_bytes);

        let out = reduce(&raw, "handled", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(!out.reduced);
        assert_eq!(out.text, raw);
        assert_eq!(out.kept_tokens, out.total_tokens);
        assert!(out.stored.is_none(), "nothing is stored for a rejected input");
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[test]
    fn output_is_cleaned_and_stored() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let raw = format!("{}\n\n\n\nend", log_text());
        let out = reduce(&raw, "handled", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(out.reduced);
        let stored = out.stored.clone().expect("output reductions are stored");
        assert!(stored.exists());
        assert!(stored.to_string_lossy().ends_with(".txt"));
        assert_eq!(std::fs::read_to_string(&stored).unwrap(), clean(&raw, Kind::Text, false));
        assert!(out.text.contains(&stored.display().to_string()), "{}", out.text);
        assert!(out.text.contains("chosen for: \"handled\""));
        assert!(out.text.starts_with("[ctxsift: showing ~"));
        assert!(out.kept_tokens < out.total_tokens);
        assert_rendered_shape(&out.text);
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.ends_with(".tmp"), "no temporary files survive the store");
        }
    }

    #[test]
    fn the_header_counts_the_rendered_body() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let raw = log_text();
        let out = reduce(&raw, "handled", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(out.reduced);
        let header = out.text.lines().next().unwrap();
        let body = out.text.split_once('\n').map_or("", |(_, body)| body);
        let expected_kept = format!("showing ~{} of", est_tokens(body));
        let expected_total = format!("of ~{} tokens", est_tokens(&clean(&raw, Kind::Text, false)));

        assert!(header.contains(&expected_kept), "header {header:?} should contain {expected_kept:?}");
        assert!(header.contains(&expected_total), "header {header:?} should contain {expected_total:?}");
    }

    #[test]
    fn file_sources_are_not_stored() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let source = Source::File {
            path: PathBuf::from("/tmp/example.log"),
            start_line: 1,
        };
        let out = reduce(&log_text(), "request", &source, &cfg, &LexicalScorer).unwrap();

        assert!(out.reduced);
        assert!(out.stored.is_none());
        assert!(out.text.contains("/tmp/example.log"));
        assert_rendered_shape(&out.text);
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none(), "file reads must not be stored");
    }

    #[test]
    fn file_line_numbers_follow_start_line() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let source = Source::File {
            path: PathBuf::from("chunk.log"),
            start_line: 500,
        };
        // An empty query leaves every score at zero, so the chunks are taken in index order.
        let out = reduce(&log_text(), "", &source, &cfg, &LexicalScorer).unwrap();

        assert!(out.reduced);
        assert!(out.text.lines().nth(1).unwrap().starts_with("500\t"));
    }

    #[test]
    fn file_sources_do_not_force_the_first_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(dir.path());
        cfg.budget_tokens = 40; // room for a single chunk
        let mut lines: Vec<String> = (1..=40).map(|n| format!("line {n}: filler {}", "x".repeat(40))).collect();
        lines[4] = format!("line 5: the needle sits here {}", "y".repeat(40));
        let raw = lines.join("\n");
        let source = Source::File {
            path: PathBuf::from("app.log"),
            start_line: 1,
        };

        let out = reduce(&raw, "", &source, &cfg, &KeywordScorer("needle")).unwrap();
        assert!(out.reduced);
        let first = out.text.lines().nth(1).unwrap();
        assert!(first.starts_with('…'), "a file read does not pin the head: {first}");
        assert!(out.text.contains("needle"));

        // The same output from a command keeps its first chunk.
        let output = reduce(&raw, "", &Source::Output, &cfg, &KeywordScorer("needle")).unwrap();
        assert!(output.text.lines().nth(1).unwrap().starts_with("1\t"));
    }

    #[test]
    fn an_incompressible_output_is_returned_raw_but_still_stored() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(dir.path());
        cfg.threshold_tokens = 1;
        cfg.budget_tokens = 10_000;
        cfg.chunk_tokens = 10_000;
        let raw = "alpha beta gamma\nsecond line here\nthird line items";
        let out = reduce(raw, "alpha", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(!out.reduced, "everything fits, so the header would only add tokens: {}", out.text);
        assert_eq!(out.text, raw);
        assert_eq!(out.kept_tokens, out.total_tokens);
        assert!(out.stored.is_some());
    }

    #[test]
    fn nothing_selected_is_returned_raw() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(dir.path());
        cfg.budget_tokens = 0;
        let raw = log_text();
        let out = reduce(&raw, "handled", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(!out.reduced, "an empty selection is not a reduction");
        assert_eq!(out.text, raw);
        assert_eq!(out.kept_tokens, out.total_tokens);
        assert!(out.stored.is_some(), "the full text is still stored");
    }

    #[test]
    fn empty_query_is_named_in_the_header() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let out = reduce(&log_text(), "   ", &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(out.reduced);
        assert!(out.text.contains("chosen for: \"(no question)\""));
    }

    #[test]
    fn long_queries_are_cut_to_120_characters() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let out = reduce(&log_text(), &"q".repeat(200), &Source::Output, &cfg, &LexicalScorer).unwrap();

        assert!(out.text.contains(&format!("{}…", "q".repeat(120))));
        assert!(!out.text.contains(&"q".repeat(121)));
    }

    #[test]
    fn a_failing_scorer_falls_back_to_lexical_scores() {
        struct Broken;

        impl Scorer for Broken {
            fn score(&self, _query: &str, _docs: &[&str]) -> anyhow::Result<Vec<f32>> {
                anyhow::bail!("model is down")
            }
        }

        let docs = ["alpha ", "beta", "gamma"];
        let scores = score_chunks(&docs, "beta", &config(Path::new(".")), &Broken);
        let lexical = LexicalScorer.score("beta", &docs).unwrap();

        assert_eq!(scores, lexical);
    }

    #[test]
    fn a_lexical_scorer_is_asked_only_once() {
        use std::cell::Cell;

        struct Counting {
            calls: Cell<usize>,
        }

        impl Scorer for Counting {
            fn is_lexical(&self) -> bool {
                true
            }

            fn score(&self, _query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
                self.calls.set(self.calls.get() + 1);
                Ok(vec![0.0; docs.len()])
            }
        }

        let docs: Vec<&str> = (0..100).map(|_| "some document text").collect();
        let mut cfg = config(Path::new("."));
        cfg.rerank_max_docs = 1;
        let scorer = Counting { calls: Cell::new(0) };

        let scores = score_chunks(&docs, "query", &cfg, &scorer);

        assert_eq!(scorer.calls.get(), 1, "the lexical scorer is not consulted twice");
        assert_eq!(scores.len(), docs.len());
    }

    #[test]
    fn only_the_lexical_top_docs_go_to_the_model() {
        use std::cell::RefCell;

        struct Recorder {
            seen: RefCell<Vec<String>>,
        }

        impl Scorer for Recorder {
            fn score(&self, _query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
                self.seen.borrow_mut().extend(docs.iter().map(|doc| doc.to_string()));
                Ok(vec![7.0; docs.len()])
            }
        }

        // "alpha" ties between doc 0 and doc 2; the lower index wins the single slot.
        let docs = ["alpha one", "beta gamma", "alpha two"];
        let mut cfg = config(Path::new("."));
        cfg.rerank_max_docs = 1;
        let recorder = Recorder { seen: RefCell::new(Vec::new()) };
        let scores = score_chunks(&docs, "alpha", &cfg, &recorder);

        let seen = recorder.seen.borrow();
        assert_eq!(seen.len(), 1, "only the lexical top-N is sent: {seen:?}");
        assert_eq!(seen[0], "alpha one");
        drop(seen);
        assert_eq!(scores.len(), 3);
        assert_eq!(scores[0], 7.0);
        // Everything else ranks far below every candidate.
        assert!(scores[1] <= -900_000.0);
        assert!(scores[2] <= -900_000.0);
    }
}
