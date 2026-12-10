//! Integration tests for the `reduce` pipeline and the Claude Code PostToolUse `hook`.
//!
//! Only the public API described in docs/SPEC.md is used: `reduce::{reduce, Source}`,
//! `hook::handle`, `score::Scorer`, `Config` and `est_tokens`.
//!
//! The fixtures use `threshold_tokens: 50`, `budget_tokens: 40`, `chunk_tokens: 20` and a
//! fresh temp directory as `store_dir`. Lines are exactly 76 characters (19 estimated
//! tokens), so at `chunk_tokens: 20` every line is its own chunk and two chunks fit the
//! budget exactly.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde_json::{json, Value};

use ctxsift::hook;
use ctxsift::reduce::{reduce, Source};
use ctxsift::score::Scorer;
use ctxsift::{est_tokens, Config};

/// Length of every generated line: 76 chars = 19 estimated tokens.
const LINE_LEN: usize = 76;

/// Serialises the tests that touch process-wide environment variables.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------- fixtures

struct Fixture {
    dir: tempfile::TempDir,
    cfg: Config,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let cfg = Config {
            threshold_tokens: 50,
            budget_tokens: 40,
            chunk_tokens: 20,
            rerank_url: None,
            rerank_model: None,
            rerank_max_docs: 64,
            max_input_bytes: 8 * 1024 * 1024,
            store_dir: dir.path().join("store"),
        };
        Fixture { dir, cfg }
    }

    fn dir(&self) -> &Path {
        self.dir.path()
    }

    /// Names of the files in the store directory (empty when the directory is missing).
    fn stored_names(&self) -> Vec<String> {
        let mut names: Vec<String> = match fs::read_dir(&self.cfg.store_dir) {
            Ok(entries) => entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect(),
            Err(_) => Vec::new(),
        };
        names.sort();
        names
    }
}

fn padded(label: &str) -> String {
    assert!(label.len() < LINE_LEN, "label {label:?} leaves room for padding");
    let mut line = String::from(label);
    line.push_str(&"x".repeat(LINE_LEN - label.len()));
    line
}

fn numbered_lines(count: usize) -> Vec<String> {
    (1..=count).map(|index| padded(&format!("line {index:02} "))).collect()
}

/// Guards the arithmetic the selection tests rely on.
fn assert_single_line_chunks(cfg: &Config, lines: &[String]) {
    assert_eq!(est_tokens(&lines[0]), 19);
    let pair = format!("{}\n{}", lines[0], lines[1]);
    assert!(est_tokens(&pair) > cfg.chunk_tokens, "two 76-char lines never share a chunk");
    assert!(est_tokens(&pair) <= cfg.budget_tokens, "two chunks fit the budget");
}

// ---------------------------------------------------------------- scorers

/// Scores documents that contain a keyword high and everything else low.
struct KeywordScorer {
    keyword: String,
}

impl KeywordScorer {
    fn new(keyword: &str) -> Self {
        KeywordScorer { keyword: keyword.to_string() }
    }
}

impl Scorer for KeywordScorer {
    fn score(&self, _query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        Ok(docs
            .iter()
            .map(|doc| if doc.contains(&self.keyword) { 10.0 } else { 0.0 })
            .collect())
    }
}

/// Always fails, like an unreachable rerank server.
struct FailingScorer;

impl Scorer for FailingScorer {
    fn score(&self, _query: &str, _docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("rerank server is down")
    }
}

/// Non-lexical scorer that records how many documents it was asked to score.
#[derive(Default)]
struct CountingScorer {
    calls: AtomicUsize,
    docs_per_call: Mutex<Vec<usize>>,
}

impl CountingScorer {
    fn new() -> Self {
        CountingScorer::default()
    }

    fn docs_per_call(&self) -> Vec<usize> {
        self.docs_per_call
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn total_docs(&self) -> usize {
        self.docs_per_call().iter().sum()
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Scorer for CountingScorer {
    fn score(&self, _query: &str, docs: &[&str]) -> anyhow::Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.docs_per_call
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(docs.len());
        Ok((0..docs.len()).map(|index| 1.0 - index as f32 * 0.01).collect())
    }
}

// ---------------------------------------------------------------- render parsing

#[derive(Debug)]
enum RenderedLine {
    Selected { number: usize, text: String },
    Omitted { from: usize, to: usize },
}

fn header_of(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

fn assert_header_query(text: &str, expected: &str) {
    let header = header_of(text);
    let fragment = format!("chosen for: \"{expected}\"");
    assert!(header.contains(&fragment), "header {header:?} should contain {fragment:?}");
}

/// Parses `[ctxsift: showing ~K of ~T tokens,` out of the header line.
fn header_token_counts(text: &str) -> (usize, usize) {
    let header = header_of(text);
    let rest = header
        .strip_prefix("[ctxsift: showing ~")
        .unwrap_or_else(|| panic!("header starts with the token counts: {header:?}"));
    let (kept, rest) = rest
        .split_once(" of ~")
        .unwrap_or_else(|| panic!("header carries a total: {header:?}"));
    let (total, rest) = rest
        .split_once(" tokens,")
        .unwrap_or_else(|| panic!("header closes the token counts: {header:?}"));
    assert!(
        rest.starts_with(" chosen for: "),
        "header continues with the query: {header:?}"
    );
    (
        kept.parse().expect("kept token count"),
        total.parse().expect("total token count"),
    )
}

fn parse_render(text: &str) -> (String, Vec<RenderedLine>) {
    let mut lines = text.split('\n');
    let header = lines.next().unwrap_or_default().to_string();
    let mut items = Vec::new();
    for line in lines {
        match line.strip_prefix("… [") {
            Some(rest) => {
                let body = rest.strip_suffix(" omitted]").expect("omission marker ends with ' omitted]'");
                if let Some(range) = body.strip_prefix("lines ") {
                    let (from, to) = range.split_once('-').expect("omission range is a-b");
                    items.push(RenderedLine::Omitted {
                        from: from.parse().expect("range start"),
                        to: to.parse().expect("range end"),
                    });
                } else if let Some(single) = body.strip_prefix("line ") {
                    let number = single.parse().expect("single omitted line");
                    items.push(RenderedLine::Omitted { from: number, to: number });
                } else {
                    panic!("unexpected omission marker: {line:?}");
                }
            }
            None => {
                let (number, body) = line
                    .split_once('\t')
                    .unwrap_or_else(|| panic!("selected line {line:?} has a line-number prefix"));
                items.push(RenderedLine::Selected {
                    number: number.parse().expect("line number"),
                    text: body.to_string(),
                });
            }
        }
    }
    (header, items)
}

/// Checks the rendered text against the source lines and returns the selected line numbers.
fn check_render(text: &str, source_lines: &[String], first_line: usize) -> Vec<usize> {
    assert!(!text.is_empty(), "rendered text is never empty");
    assert!(!text.ends_with('\n'), "rendered text has no trailing newline");

    let (header, items) = parse_render(text);
    assert!(header.starts_with("[ctxsift: "), "first line is the header, got {header:?}");

    let last_line = first_line + source_lines.len() - 1;
    let mut covered = vec![0usize; source_lines.len()];
    let mut selected = Vec::new();
    for item in &items {
        match item {
            RenderedLine::Selected { number, text } => {
                assert!(
                    (first_line..=last_line).contains(number),
                    "line {number} is inside {first_line}..={last_line}"
                );
                assert_eq!(text, &source_lines[number - first_line], "line {number} is shown verbatim");
                covered[number - first_line] += 1;
                selected.push(*number);
            }
            RenderedLine::Omitted { from, to } => {
                assert!(from <= to, "omitted range {from}-{to} is ordered");
                assert!(
                    *from >= first_line && *to <= last_line,
                    "omitted range {from}-{to} is inside {first_line}..={last_line}"
                );
                for line in *from..=*to {
                    covered[line - first_line] += 1;
                }
            }
        }
    }

    assert!(covered.iter().all(|&count| count == 1), "every line appears once, got {covered:?}");
    assert!(
        selected.windows(2).all(|pair| pair[0] < pair[1]),
        "selected lines ascend, got {selected:?}"
    );
    selected
}

// ---------------------------------------------------------------- reduce: passthrough

#[test]
fn output_below_the_threshold_passes_through_unchanged() {
    let fixture = Fixture::new();
    let raw = "tiny output\nsecond line";
    assert!(est_tokens(raw) < fixture.cfg.threshold_tokens);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(!reduced.reduced);
    assert_eq!(reduced.text, raw);
    assert_eq!(reduced.total_tokens, est_tokens(raw));
    assert_eq!(reduced.kept_tokens, reduced.total_tokens);
    assert!(reduced.stored.is_none());
    assert!(fixture.stored_names().is_empty(), "nothing is stored below the threshold");
}

// ---------------------------------------------------------------- reduce: output source

#[test]
fn output_source_stores_cleaned_text_and_the_raw_text_separately() {
    let fixture = Fixture::new();
    let lines = numbered_lines(10);
    // ANSI colour codes are stripped by `clean`, so the raw input differs from
    // the text that is stored as `{name}.txt`.
    let dirty: Vec<String> = lines
        .iter()
        .map(|line| format!("\u{1b}[32m{line}\u{1b}[0m"))
        .collect();
    let raw = dirty.join("\n");
    let cleaned = lines.join("\n");
    assert_ne!(raw, cleaned);
    assert!(raw.len() < fixture.cfg.max_input_bytes);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(reduced.reduced);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert!(reduced.total_tokens > fixture.cfg.threshold_tokens);

    let stored = reduced.stored.clone().expect("command output is stored");
    let stored_name = stored.to_string_lossy().to_string();
    assert!(stored_name.ends_with(".txt"), "stored path {stored_name:?} is a .txt file");
    assert!(!stored_name.ends_with(".raw.txt"), "stored is the cleaned copy");
    assert!(stored.exists(), "stored path {stored_name:?} exists");
    assert_eq!(
        fs::read_to_string(&stored).expect("stored .txt readable"),
        cleaned,
        "the .txt holds the cleaned text, not the raw input"
    );
    let raw_path = stored.with_extension("raw.txt");
    assert_eq!(
        fs::read_to_string(&raw_path).expect("stored .raw.txt readable"),
        raw,
        "the .raw.txt holds the raw input"
    );
    assert!(fixture.stored_names().contains(&stored.file_name().unwrap().to_string_lossy().into_owned()));

    let header = header_of(&reduced.text);
    assert!(header.contains(&stored_name), "header {header:?} names the stored file");
    assert!(
        header.contains(&format!("of ~{} tokens,", est_tokens(&cleaned))),
        "header {header:?} counts the cleaned text"
    );
    assert!(header.contains("chosen for: \"needle\""), "header {header:?} names the query");
    assert!(header.contains("Full text: "));
    assert!(header.ends_with("Read it with offset/limit or grep for anything not shown.]"));

    assert_single_line_chunks(&fixture.cfg, &lines);
    assert_eq!(check_render(&reduced.text, &lines, 1), vec![1, 2]);
    assert!(!reduced.text.ends_with('\n'));
}

#[test]
fn long_queries_are_cut_at_120_characters_with_an_ellipsis() {
    let fixture = Fixture::new();
    let raw = numbered_lines(12).join("\n");
    let query = "q".repeat(200);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, &query, &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert!(reduced.reduced);

    let header = header_of(&reduced.text);
    let expected = format!("chosen for: \"{}…\"", "q".repeat(120));
    assert!(header.contains(&expected), "header {header:?} should contain {expected:?}");
    assert!(!header.contains(&"q".repeat(121)), "the query is cut before 121 characters");
}

#[test]
fn empty_query_is_written_as_no_question() {
    let fixture = Fixture::new();
    let raw = numbered_lines(12).join("\n");

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "", &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert!(reduced.reduced);

    let header = header_of(&reduced.text);
    assert!(header.contains("chosen for: \"(no question)\""), "header {header:?}");
    assert!(!header.contains("chosen for: \"\""), "the empty query is never shown as an empty string");
}

// ---------------------------------------------------------------- reduce: file source

#[test]
fn file_source_keeps_real_line_numbers_and_stores_nothing() {
    let fixture = Fixture::new();
    let lines = numbered_lines(10);
    let raw = lines.join("\n");
    let path = PathBuf::from("/srv/app/src/report.rs");

    let scorer = KeywordScorer::new("needle");
    let source = Source::File { path: path.clone(), start_line: 40 };
    let reduced = reduce(&raw, "needle", &source, &fixture.cfg, &scorer).expect("reduce");

    assert!(reduced.reduced);
    assert!(reduced.stored.is_none(), "file reads are not stored");
    assert!(fixture.stored_names().is_empty(), "file reads write nothing to the store");

    let header = header_of(&reduced.text);
    assert!(header.contains("Full text: /srv/app/src/report.rs"), "header {header:?}");
    assert!(header.contains("chosen for: \"needle\""));

    let selected = check_render(&reduced.text, &lines, 40);
    assert_eq!(selected, vec![40, 41]);
    assert!(reduced.text.contains("40\t"), "numbering starts at start_line");
    assert!(!reduced.text.contains("\n1\t"), "numbering never restarts at 1");
}

// ---------------------------------------------------------------- reduce: selection

#[test]
fn the_first_chunk_and_error_chunks_are_always_kept() {
    let fixture = Fixture::new();
    let mut lines = numbered_lines(10);
    lines[1] = padded("needle in the config ");
    lines[4] = padded("errors are only a near miss ");
    lines[8] = padded("error: connection refused ");
    let raw = lines.join("\n");

    assert_single_line_chunks(&fixture.cfg, &lines);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert!(reduced.reduced);
    assert!(reduced.stored.is_some());

    let selected = check_render(&reduced.text, &lines, 1);
    assert_eq!(
        selected,
        vec![1, 9],
        "line 1 (first chunk) and line 9 (error chunk) are kept, the keyword line does not fit"
    );
    assert!(!reduced.text.contains(&lines[1]), "the well-scoring chunk lost to the budget");
    assert!(!reduced.text.contains(&lines[4]), "\"errors\" is not the error word");
}

#[test]
fn selected_lines_are_verbatim_with_line_number_prefixes_and_omission_markers() {
    let fixture = Fixture::new();
    let mut lines = numbered_lines(12);
    lines[2] = padded("needle is on line three ");
    let raw = lines.join("\n");

    assert_single_line_chunks(&fixture.cfg, &lines);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert!(reduced.reduced);

    let selected = check_render(&reduced.text, &lines, 1);
    assert_eq!(selected, vec![1, 3]);

    let rendered: Vec<&str> = reduced.text.lines().collect();
    assert_eq!(rendered[1], format!("1\t{}", lines[0]));
    assert_eq!(rendered[2], "… [line 2 omitted]");
    assert_eq!(rendered[3], format!("3\t{}", lines[2]));
    assert_eq!(rendered[4], "… [lines 4-12 omitted]");
    assert_eq!(rendered.len(), 5, "nothing after the trailing marker: {rendered:?}");
}

#[test]
fn a_failing_scorer_falls_back_to_the_lexical_scores() {
    let fixture = Fixture::new();
    let mut lines = numbered_lines(10);
    lines[1] = padded("needle in the config ");
    let raw = lines.join("\n");

    assert_single_line_chunks(&fixture.cfg, &lines);

    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &FailingScorer)
        .expect("a scorer error is not fatal");
    assert!(reduced.reduced);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));

    // The lexical fallback still ranks the keyword line first, so it is selected.
    assert_eq!(check_render(&reduced.text, &lines, 1), vec![1, 2]);
    assert!(reduced.text.contains(&lines[1]));
}

#[test]
fn the_never_worse_rule_returns_the_raw_output() {
    let mut fixture = Fixture::new();
    // Everything fits, so the render would be the whole text plus a header.
    fixture.cfg.budget_tokens = 10_000;
    let lines = numbered_lines(10);
    let raw = lines.join("\n");
    assert!(est_tokens(&raw) > fixture.cfg.threshold_tokens);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(!reduced.reduced, "an oversized render is never returned as reduced");
    assert_eq!(reduced.text, raw);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert!(!reduced.text.contains("[ctxsift:"), "the raw text is returned without a header");
    let stored = reduced.stored.as_ref().expect("the full text is still stored");
    assert!(stored.exists());
}

#[test]
fn prefilter_sends_at_most_rerank_max_docs_to_a_non_lexical_scorer() {
    let mut fixture = Fixture::new();
    fixture.cfg.rerank_max_docs = 3;
    let lines = numbered_lines(10);
    let raw = lines.join("\n");
    assert_single_line_chunks(&fixture.cfg, &lines);

    let scorer = CountingScorer::new();
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert_eq!(reduced.total_tokens, est_tokens(&raw));

    assert!(scorer.calls() >= 1, "the non-lexical scorer is used for the top candidates");
    assert_eq!(
        scorer.total_docs(),
        3,
        "at most rerank_max_docs documents are sent, saw {:?}",
        scorer.docs_per_call()
    );
    assert!(scorer.docs_per_call().iter().all(|&docs| docs <= 3));

    // With a prefilter wide enough, every chunk reaches the scorer.
    let mut wide = Fixture::new();
    wide.cfg.rerank_max_docs = 1_000;
    let scorer = CountingScorer::new();
    let reduced = reduce(&raw, "needle", &Source::Output, &wide.cfg, &scorer).expect("reduce");
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert_eq!(scorer.total_docs(), 10, "ten one-line chunks are all scored, saw {:?}", scorer.docs_per_call());
}

#[test]
fn input_above_max_input_bytes_passes_through() {
    let mut fixture = Fixture::new();
    fixture.cfg.max_input_bytes = 4 * 1024;
    let lines = numbered_lines(60);
    let raw = lines.join("\n");
    assert!(raw.len() > fixture.cfg.max_input_bytes, "the input exceeds the byte cap");
    assert!(est_tokens(&raw) > fixture.cfg.threshold_tokens);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(!reduced.reduced);
    assert_eq!(reduced.text, raw);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert_eq!(reduced.kept_tokens, reduced.total_tokens);
    assert!(reduced.stored.is_none(), "an input above the byte cap is not stored");
    assert!(fixture.stored_names().is_empty());
}

#[test]
fn all_blank_input_is_returned_unreduced() {
    let fixture = Fixture::new();
    let raw = vec![""; 20_000].join("\n");
    assert!(est_tokens(&raw) > fixture.cfg.threshold_tokens);
    assert!(raw.len() < fixture.cfg.max_input_bytes);

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(!reduced.reduced, "a text without chunks is never returned as reduced");
    assert_eq!(reduced.text, raw);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert!(
        reduced.stored.is_some(),
        "the input is stored before the empty render is rejected"
    );
}

#[test]
fn a_budget_too_small_to_select_anything_returns_the_raw_output() {
    let mut fixture = Fixture::new();
    fixture.cfg.budget_tokens = 1;
    let lines = numbered_lines(10);
    let raw = lines.join("\n");
    assert_eq!(est_tokens(&lines[0]), 19);
    assert!(
        fixture.cfg.budget_tokens < est_tokens(&lines[0]),
        "no chunk can fit the budget"
    );

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");

    assert!(!reduced.reduced, "an empty selection is never returned as reduced");
    assert_eq!(reduced.text, raw);
    assert_eq!(reduced.total_tokens, est_tokens(&raw));
    assert!(
        reduced.stored.is_some(),
        "the input is stored before the empty selection is rejected"
    );
}

#[test]
fn file_source_does_not_force_the_first_chunk() {
    let mut fixture = Fixture::new();
    // Only one 19-token chunk fits, so the first chunk can only survive on merit.
    fixture.cfg.budget_tokens = 20;
    let mut lines = numbered_lines(10);
    lines[5] = padded("needle appears only here ");
    let raw = lines.join("\n");

    assert_eq!(est_tokens(&lines[0]), 19);
    assert!(
        est_tokens(&format!("{}\n{}", lines[0], lines[1])) > fixture.cfg.chunk_tokens,
        "every line is its own chunk"
    );

    let path = PathBuf::from("/srv/app/src/module.rs");
    let source = Source::File { path, start_line: 1 };
    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &source, &fixture.cfg, &scorer).expect("reduce");

    assert!(reduced.reduced);
    assert!(reduced.stored.is_none());
    let selected = check_render(&reduced.text, &lines, 1);
    assert_eq!(selected, vec![6], "a file read selects only the relevant chunk");
    assert!(
        !reduced.text.contains(&lines[0]),
        "the first chunk of a file is not forced"
    );
}

#[test]
fn the_header_token_count_matches_the_rendered_body() {
    let fixture = Fixture::new();
    let lines = numbered_lines(12);
    let raw = lines.join("\n");

    let scorer = KeywordScorer::new("needle");
    let reduced = reduce(&raw, "needle", &Source::Output, &fixture.cfg, &scorer).expect("reduce");
    assert!(reduced.reduced);

    let (kept, total) = header_token_counts(&reduced.text);
    let body = reduced
        .text
        .split_once('\n')
        .expect("a reduced text has a header and a body")
        .1;
    assert_eq!(kept, est_tokens(body), "showing ~K is est_tokens of everything after the header");
    assert_eq!(total, est_tokens(&raw), "of ~T is est_tokens of the cleaned text");
    assert!(kept < total, "a reduced render is smaller than the full text");
}

// ---------------------------------------------------------------- hook helpers

fn transcript_with(question: &str) -> Vec<Value> {
    vec![
        json!({"type": "user", "message": {"role": "user", "content": question}}),
        json!({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "let me run it"}]}}),
        // Only tool_result blocks: this user line must be skipped.
        json!({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "done"}]}}),
    ]
}

fn write_transcript(path: &Path, lines: &[Value]) -> PathBuf {
    let body: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
    fs::write(path, body.join("\n") + "\n").expect("transcript written");
    path.to_path_buf()
}

fn bash_response(stdout: &str, stderr: &str) -> Value {
    json!({
        "stdout": stdout,
        "stderr": stderr,
        "interrupted": false,
        "isImage": false,
        "noOutputExpected": false,
    })
}

fn hook_input(tool_name: &str, tool_input: Value, tool_response: Value, transcript: &Path) -> String {
    json!({
        "session_id": "test-session",
        "transcript_path": transcript.to_string_lossy().to_string(),
        "cwd": "/tmp/project",
        "permission_mode": "default",
        "hook_event_name": "PostToolUse",
        "tool_name": tool_name,
        "tool_input": tool_input,
        "tool_response": tool_response,
        "tool_use_id": "toolu_test",
    })
    .to_string()
}

fn bash_hook_input(stdout: &str, description: &str, question: &str) -> (Fixture, String) {
    let fixture = Fixture::new();
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with(question));
    let input = hook_input(
        "Bash",
        json!({"command": "cargo build --release", "description": description}),
        bash_response(stdout, ""),
        &transcript,
    );
    (fixture, input)
}

fn read_file_field(updated: &Value, key: &str) -> Value {
    updated["file"][key].clone()
}

fn sorted_keys(value: &Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .expect("expected a JSON object")
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

// ---------------------------------------------------------------- hook: Bash

#[test]
fn bash_output_is_reduced_and_only_the_stdout_field_changes() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let stdout = numbered_lines(10).join("\n");
    let original = bash_response(&stdout, "warning: unused import");
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("why did the build fail"));
    let input = hook_input(
        "Bash",
        json!({"command": "cargo build --release", "description": "check the build logs"}),
        original.clone(),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("a large bash output is reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");

    assert_eq!(value.as_object().expect("object").len(), 1, "only hookSpecificOutput is added: {value}");
    let specific = value["hookSpecificOutput"].as_object().expect("hookSpecificOutput object");
    assert_eq!(specific.len(), 2, "hookEventName plus updatedToolOutput: {specific:?}");
    assert_eq!(specific["hookEventName"], "PostToolUse");

    let updated = &specific["updatedToolOutput"];
    assert_eq!(sorted_keys(updated), sorted_keys(&original), "every original field is kept");
    assert_eq!(updated["stderr"], original["stderr"]);
    assert_eq!(updated["interrupted"], original["interrupted"]);
    assert_eq!(updated["isImage"], original["isImage"]);
    assert_eq!(updated["noOutputExpected"], original["noOutputExpected"]);

    let reduced = updated["stdout"].as_str().expect("stdout stays a string");
    assert_ne!(reduced, stdout.as_str());
    assert_header_query(reduced, "check the build logs — why did the build fail");
    assert!(header_of(reduced).contains("Full text: "));
    check_render(reduced, &numbered_lines(10), 1);
}

// ---------------------------------------------------------------- hook: Read

#[test]
fn read_content_is_reduced_from_the_requested_start_line() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let content = numbered_lines(10).join("\n");
    let file_path = "/Users/dev/project/src/main.rs";
    let original = json!({
        "type": "text",
        "file": {
            "filePath": file_path,
            "content": content.clone(),
            "numLines": 10,
            "startLine": 100,
            "totalLines": 250,
        },
    });
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("what does main do"));
    let input = hook_input(
        "Read",
        json!({"file_path": file_path, "offset": 100, "limit": 10}),
        original.clone(),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("a large file read is reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let updated = &value["hookSpecificOutput"]["updatedToolOutput"];

    assert_eq!(updated["type"], original["type"]);
    assert_eq!(read_file_field(updated, "filePath"), original["file"]["filePath"]);
    assert_eq!(read_file_field(updated, "numLines"), original["file"]["numLines"]);
    assert_eq!(read_file_field(updated, "startLine"), original["file"]["startLine"]);
    assert_eq!(read_file_field(updated, "totalLines"), original["file"]["totalLines"]);

    let reduced = updated["file"]["content"].as_str().expect("content stays a string");
    assert_ne!(reduced, content.as_str());
    assert_header_query(reduced, "what does main do");
    assert!(
        header_of(reduced).contains("Full text: /Users/dev/project/src/main.rs"),
        "header names the file path: {:?}",
        header_of(reduced)
    );
    let selected = check_render(reduced, &numbered_lines(10), 100);
    assert_eq!(selected.first(), Some(&100), "line numbers start at startLine");
    assert!(!reduced.contains("\n1\t"));
}

#[test]
fn read_with_start_line_zero_numbers_lines_from_one() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let content = numbered_lines(10).join("\n");
    let file_path = "/Users/dev/project/src/lib.rs";
    let original = json!({
        "type": "text",
        "file": {
            "filePath": file_path,
            "content": content.clone(),
            "numLines": 10,
            "startLine": 0,
            "totalLines": 250,
        },
    });
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("what is in lib"));
    let input = hook_input(
        "Read",
        json!({"file_path": file_path, "offset": 0, "limit": 10}),
        original.clone(),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("a large file read is reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let updated = &value["hookSpecificOutput"]["updatedToolOutput"];

    assert_eq!(
        read_file_field(updated, "startLine"),
        original["file"]["startLine"],
        "startLine is reported back unchanged"
    );

    let reduced = updated["file"]["content"].as_str().expect("content stays a string");
    assert!(
        header_of(reduced).contains("Full text: /Users/dev/project/src/lib.rs"),
        "header names the file path: {:?}",
        header_of(reduced)
    );
    assert!(!reduced.contains("\n0\t"), "line 0 is never rendered");
    let selected = check_render(reduced, &numbered_lines(10), 1);
    assert_eq!(selected.first(), Some(&1), "a startLine of 0 renders from line 1");
}

// ---------------------------------------------------------------- hook: WebFetch

#[test]
fn webfetch_result_is_reduced_and_the_query_is_the_prompt() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let result = numbered_lines(10).join("\n");
    let original = json!({
        "bytes": 51_234,
        "code": 200,
        "codeText": "OK",
        "result": result.clone(),
        "durationMs": 321,
        "url": "https://example.com/docs",
    });
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("why did the build fail"));
    let input = hook_input(
        "WebFetch",
        json!({"url": "https://example.com/docs", "prompt": "how do I configure it"}),
        original.clone(),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("a large web page is reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let updated = &value["hookSpecificOutput"]["updatedToolOutput"];

    assert_eq!(sorted_keys(updated), sorted_keys(&original));
    assert_eq!(updated["bytes"], original["bytes"]);
    assert_eq!(updated["code"], original["code"]);
    assert_eq!(updated["codeText"], original["codeText"]);
    assert_eq!(updated["durationMs"], original["durationMs"]);
    assert_eq!(updated["url"], original["url"]);

    let reduced = updated["result"].as_str().expect("result stays a string");
    assert_ne!(reduced, result.as_str());
    assert_header_query(reduced, "how do I configure it");
    assert!(!reduced.contains("why did the build fail"), "the transcript is not part of a WebFetch query");
    check_render(reduced, &numbered_lines(10), 1);
}

// ---------------------------------------------------------------- hook: transcript

#[test]
fn the_latest_user_question_may_come_from_a_text_block() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let transcript = write_transcript(
        &fixture.dir().join("transcript.jsonl"),
        &[
            json!({"type": "user", "message": {"role": "user", "content": "an older question"}}),
            json!({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "the array form question"}]}}),
        ],
    );
    let input = hook_input(
        "Bash",
        json!({"command": "ls -la", "description": "inspect the page"}),
        bash_response(&numbered_lines(10).join("\n"), ""),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let reduced = value["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
        .as_str()
        .expect("stdout stays a string");

    assert_header_query(reduced, "inspect the page — the array form question");
}

#[test]
fn a_missing_transcript_leaves_only_the_tool_input_in_the_query() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let missing = fixture.dir().join("does-not-exist.jsonl");
    let input = hook_input(
        "Bash",
        json!({"command": "cargo test", "description": "run the tests"}),
        bash_response(&numbered_lines(10).join("\n"), ""),
        &missing,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let reduced = value["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
        .as_str()
        .expect("stdout stays a string");

    assert_header_query(reduced, "run the tests");
}

#[test]
fn a_huge_transcript_line_does_not_hide_the_question() {
    let _env = env_lock();
    let fixture = Fixture::new();
    // A single line far above the 1 MiB per-line limit in a transcript far above
    // the 256 KiB tail window; the question sits on the last line.
    let huge = "x".repeat(1_500_000);
    let transcript = write_transcript(
        &fixture.dir().join("transcript.jsonl"),
        &[
            json!({"type": "user", "message": {"role": "user", "content": "an old question"}}),
            json!({"type": "user", "message": {"role": "user", "content": huge}}),
            json!({"type": "user", "message": {"role": "user", "content": "the normal question"}}),
        ],
    );
    let size = fs::metadata(&transcript).expect("transcript metadata").len();
    assert!(size > 1024 * 1024, "the transcript is larger than 1 MiB, got {size}");

    let input = hook_input(
        "Bash",
        json!({"command": "cargo build", "description": "check the build"}),
        bash_response(&numbered_lines(10).join("\n"), ""),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let reduced = value["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
        .as_str()
        .expect("stdout stays a string");

    assert_header_query(reduced, "check the build — the normal question");
}

#[test]
fn a_transcript_larger_than_256_kib_still_yields_the_latest_question() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let mut lines = vec![json!({
        "type": "user",
        "message": {"role": "user", "content": "an old question from the start of the file"},
    })];
    for index in 0..400 {
        lines.push(json!({
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": format!("filler {index} {}", "y".repeat(700))}]},
        }));
    }
    lines.push(json!({
        "type": "user",
        "message": {"role": "user", "content": "the normal question"},
    }));
    let transcript = write_transcript(&fixture.dir().join("transcript.jsonl"), &lines);
    let size = fs::metadata(&transcript).expect("transcript metadata").len();
    assert!(size > 256 * 1024, "the transcript is larger than 256 KiB, got {size}");

    let input = hook_input(
        "Bash",
        json!({"command": "cargo build", "description": "check the build"}),
        bash_response(&numbered_lines(10).join("\n"), ""),
        &transcript,
    );

    let scorer = KeywordScorer::new("needle");
    let out = hook::handle(&input, &fixture.cfg, &scorer)
        .expect("handle does not error")
        .expect("reduced");
    let value: Value = serde_json::from_str(&out).expect("hook output is JSON");
    let reduced = value["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
        .as_str()
        .expect("stdout stays a string");

    assert_header_query(reduced, "check the build — the normal question");
}

// ---------------------------------------------------------------- hook: leave alone

#[test]
fn small_outputs_and_unhandled_tools_return_none() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let scorer = KeywordScorer::new("needle");
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("what happened"));

    let small = hook_input(
        "Bash",
        json!({"command": "ls", "description": "list files"}),
        bash_response("src\ntests", ""),
        &transcript,
    );
    assert!(hook::handle(&small, &fixture.cfg, &scorer).expect("no error").is_none());

    let unknown = hook_input(
        "Glob",
        json!({"pattern": "**/*.rs"}),
        json!({"output": numbered_lines(10).join("\n")}),
        &transcript,
    );
    assert!(hook::handle(&unknown, &fixture.cfg, &scorer).expect("no error").is_none());
}

#[test]
fn a_small_output_needs_no_transcript() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let missing = fixture.dir().join("does-not-exist.jsonl");
    assert!(!missing.exists());

    let input = hook_input(
        "Bash",
        json!({"command": "ls", "description": "list files"}),
        bash_response("src\ntests", ""),
        &missing,
    );

    let scorer = KeywordScorer::new("needle");
    assert!(
        hook::handle(&input, &fixture.cfg, &scorer).expect("no error").is_none(),
        "a small output is skipped without looking for the transcript"
    );
}

#[test]
fn missing_fields_return_none() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let scorer = KeywordScorer::new("needle");
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("what happened"));

    assert!(hook::handle("{}", &fixture.cfg, &scorer).expect("no error").is_none());

    let no_response = json!({
        "tool_name": "Bash",
        "tool_input": {"command": "cargo build", "description": "check the build logs"},
        "transcript_path": transcript.to_string_lossy().to_string(),
    })
    .to_string();
    assert!(hook::handle(&no_response, &fixture.cfg, &scorer).expect("no error").is_none());

    let no_stdout = hook_input(
        "Bash",
        json!({"command": "cargo build", "description": "check the build logs"}),
        json!({"stderr": "boom", "interrupted": false, "isImage": false, "noOutputExpected": false}),
        &transcript,
    );
    assert!(hook::handle(&no_stdout, &fixture.cfg, &scorer).expect("no error").is_none());

    let read_without_file = hook_input(
        "Read",
        json!({"file_path": "/tmp/x.rs"}),
        json!({"type": "text"}),
        &transcript,
    );
    assert!(hook::handle(&read_without_file, &fixture.cfg, &scorer).expect("no error").is_none());

    let webfetch_without_result = hook_input(
        "WebFetch",
        json!({"url": "https://example.com", "prompt": "what is this"}),
        json!({"bytes": 10, "code": 200, "codeText": "OK", "durationMs": 5, "url": "https://example.com"}),
        &transcript,
    );
    assert!(hook::handle(&webfetch_without_result, &fixture.cfg, &scorer).expect("no error").is_none());
}

#[test]
fn images_and_non_text_reads_return_none() {
    let _env = env_lock();
    let fixture = Fixture::new();
    let scorer = KeywordScorer::new("needle");
    let transcript =
        write_transcript(&fixture.dir().join("transcript.jsonl"), &transcript_with("what happened"));
    let big = numbered_lines(10).join("\n");

    let image = hook_input(
        "Bash",
        json!({"command": "screenshot", "description": "take a screenshot"}),
        json!({
            "stdout": big.clone(),
            "stderr": "",
            "interrupted": false,
            "isImage": true,
            "noOutputExpected": false,
        }),
        &transcript,
    );
    assert!(hook::handle(&image, &fixture.cfg, &scorer).expect("no error").is_none());

    let binary_read = hook_input(
        "Read",
        json!({"file_path": "/tmp/report.pdf"}),
        json!({
            "type": "image",
            "file": {
                "filePath": "/tmp/report.pdf",
                "content": big,
                "numLines": 10,
                "startLine": 1,
                "totalLines": 10,
            },
        }),
        &transcript,
    );
    assert!(hook::handle(&binary_read, &fixture.cfg, &scorer).expect("no error").is_none());
}

#[test]
fn ctxsift_disable_turns_the_hook_off() {
    let _env = env_lock();
    let (fixture, input) = bash_hook_input(&numbered_lines(10).join("\n"), "check the logs", "why is it slow");
    let scorer = KeywordScorer::new("needle");

    let enabled = hook::handle(&input, &fixture.cfg, &scorer).expect("no error");
    assert!(enabled.is_some(), "this output is reduced while the hook is enabled");

    // SAFETY: mutating the process environment is unsafe in Rust 2024; ENV_LOCK keeps
    // every other test in this binary away from CTXSIFT_DISABLE while it is set.
    unsafe { std::env::set_var("CTXSIFT_DISABLE", "1") };
    let disabled = hook::handle(&input, &fixture.cfg, &scorer);
    unsafe { std::env::remove_var("CTXSIFT_DISABLE") };

    assert!(disabled.expect("a disabled hook is not an error").is_none());
}
