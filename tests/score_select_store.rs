//! Integration tests for the `score`, `select` and `store` sections of `docs/SPEC.md`.
//!
//! The crate is treated as a black box: only `ctxsift`'s public API and the
//! behaviour described in the spec are used here.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use ctxsift::score::{LexicalScorer, RerankClient, Scorer, tokenize};
use ctxsift::select::{error_chunks, render, select};
use ctxsift::store::{prune, save};
use ctxsift::{Chunk, est_tokens};

/// U+2026, the ellipsis the spec uses in `… [lines a-b omitted]` markers.
const ELLIPSIS: &str = "\u{2026}";

// ---------------------------------------------------------------------------
// generic helpers
// ---------------------------------------------------------------------------

fn chunk(start_line: usize, end_line: usize, text: &str) -> Chunk {
    Chunk {
        start_line,
        end_line,
        text: text.to_string(),
    }
}

/// A one-line chunk whose `est_tokens` is exactly `tokens` (4 chars per token).
fn sized_chunk(line: usize, tokens: usize) -> Chunk {
    let text = "x".repeat(tokens * 4);
    assert_eq!(
        est_tokens(&text),
        tokens,
        "helper must produce the requested token count"
    );
    chunk(line, line, &text)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| item.to_string()).collect()
}

// ---------------------------------------------------------------------------
// score: tokenize
// ---------------------------------------------------------------------------

#[test]
fn tokenize_splits_camel_case_and_lowercases() {
    assert_eq!(
        tokenize("parseHttpRequest"),
        strings(&["parse", "http", "request"])
    );
    assert_eq!(tokenize("ERROR Total"), strings(&["error", "total"]));
    // Only a lowercase -> uppercase transition starts a new token.
    assert_eq!(tokenize("HTTPServer"), strings(&["httpserver"]));
}

#[test]
fn tokenize_splits_letters_and_digits() {
    assert_eq!(
        tokenize("utf8Decode2Http"),
        strings(&["utf", "decode", "http"])
    );
    assert_eq!(tokenize("port8080"), strings(&["port", "8080"]));
    // A run of digits is alphanumeric, so it survives as one token.
    assert_eq!(tokenize("8080"), strings(&["8080"]));
}

#[test]
fn tokenize_treats_separators_as_boundaries() {
    assert_eq!(
        tokenize("foo_bar-baz.qux/quux:zap"),
        strings(&["foo", "bar", "baz", "qux", "quux", "zap"])
    );
    assert_eq!(
        tokenize("/usr/local/bin/ctxsift"),
        strings(&["usr", "local", "bin", "ctxsift"])
    );
    assert_eq!(
        tokenize("Error: total_failures=3"),
        strings(&["error", "total", "failures"])
    );
}

#[test]
fn tokenize_drops_single_character_tokens() {
    assert_eq!(tokenize("a b c ab"), strings(&["ab"]));
    assert_eq!(tokenize("aB cD"), strings(&[]));
    assert!(tokenize("x 1 2 3").is_empty());
}

#[test]
fn tokenize_keeps_duplicates_in_order() {
    assert_eq!(tokenize("err err Err"), strings(&["err", "err", "err"]));
    assert_eq!(
        tokenize("bb aa bb aa"),
        strings(&["bb", "aa", "bb", "aa"])
    );
    assert_eq!(tokenize(""), strings(&[]));
    assert_eq!(tokenize("  ...  "), strings(&[]));
}

#[test]
fn tokenize_keeps_unicode_letters() {
    assert_eq!(tokenize("café YAML"), strings(&["café", "yaml"]));
    assert_eq!(tokenize("Grüße_welt"), strings(&["grüße", "welt"]));
}

// ---------------------------------------------------------------------------
// score: LexicalScorer
// ---------------------------------------------------------------------------

#[test]
fn lexical_scorer_ranks_the_relevant_document_highest() {
    let docs = [
        "the server started and listened on port 8080",
        "database connection pool exhausted after 30 seconds",
        "user authentication failed with an invalid token",
    ];

    let scores = LexicalScorer
        .score("connection pool", &docs)
        .expect("LexicalScorer never errors");

    assert_eq!(scores.len(), docs.len());
    assert!(
        scores.iter().all(|score| score.is_finite() && *score >= 0.0),
        "BM25 scores must be finite and non-negative, got {scores:?}"
    );
    assert_eq!(
        scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(index, _)| index),
        Some(1),
        "the connection-pool document must rank highest, got {scores:?}"
    );
    assert!(scores[1] > scores[0] && scores[1] > scores[2]);
}

#[test]
fn lexical_scorer_returns_zeros_for_an_empty_query() {
    let docs = ["alpha beta", "gamma delta", "epsilon"];
    let scores = LexicalScorer.score("", &docs).expect("no error");

    assert_eq!(scores, vec![0.0f32; 3]);

    // The trait is usable behind a trait object, as `reduce` relies on.
    let boxed: Box<dyn Scorer> = Box::new(LexicalScorer);
    assert_eq!(boxed.score("", &docs).expect("no error"), vec![0.0f32; 3]);
}

#[test]
fn lexical_scorer_returns_no_scores_for_no_documents() {
    assert!(
        LexicalScorer
            .score("anything at all", &[])
            .expect("no error")
            .is_empty()
    );
    assert!(LexicalScorer.score("", &[]).expect("no error").is_empty());
}

// ---------------------------------------------------------------------------
// score: RerankClient against a fake /v1/rerank server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RecordedRequest {
    request_line: String,
    body: String,
}

/// A minimal HTTP server on 127.0.0.1:0 that answers `expected` requests.
struct FakeServer {
    url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
}

impl FakeServer {
    fn start<F>(expected: usize, respond: F) -> FakeServer
    where
        F: Fn(usize, &str) -> String + Send + 'static,
    {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake rerank server");
        let addr = listener.local_addr().expect("fake server address");
        let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::clone(&requests);

        let _ = std::thread::spawn(move || {
            let mut served = 0usize;
            while served < expected {
                let (mut stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => return,
                };
                // Bounded so a mis-framed request can never hang the suite.
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                loop {
                    if served >= expected {
                        break;
                    }
                    let (request_line, body) = match read_http_request(&mut stream) {
                        Ok(Some(request)) => request,
                        _ => break,
                    };
                    shared
                        .lock()
                        .expect("fake server state")
                        .push(RecordedRequest {
                            request_line,
                            body: body.clone(),
                        });
                    let response = respond(served, &body);
                    served += 1;
                    if stream.write_all(response.as_bytes()).is_err() {
                        break;
                    }
                    let _ = stream.flush();
                }
            }
        });

        FakeServer {
            url: format!("http://127.0.0.1:{}", addr.port()),
            requests,
        }
    }

    fn recorded(&self) -> Vec<RecordedRequest> {
        self.requests.lock().expect("fake server state").clone()
    }

    fn request_count(&self) -> usize {
        self.requests.lock().expect("fake server state").len()
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<(String, String)>> {
    let mut buf: Vec<u8> = Vec::new();
    let mut scratch = [0u8; 2048];

    let header_end = loop {
        if let Some(position) = find_bytes(&buf, b"\r\n\r\n") {
            break position;
        }
        let read = stream.read(&mut scratch)?;
        if read == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&scratch[..read]);
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut content_length: Option<usize> = None;
    for line in head.split("\r\n").skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse::<usize>().ok();
            }
        }
    }

    let mut body = buf[header_end + 4..].to_vec();
    match content_length {
        Some(length) => {
            while body.len() < length {
                match stream.read(&mut scratch) {
                    Ok(0) => break,
                    Ok(read) => body.extend_from_slice(&scratch[..read]),
                    Err(_) => break,
                }
            }
            body.truncate(length);
        }
        None => loop {
            match stream.read(&mut scratch) {
                Ok(0) => break,
                Ok(read) => body.extend_from_slice(&scratch[..read]),
                Err(_) => break,
            }
        },
    }

    let request_line = head.lines().next().unwrap_or_default().to_string();
    Ok(Some((
        request_line,
        String::from_utf8_lossy(&body).into_owned(),
    )))
}

fn http_response(status: &str, body: &str) -> String {
    let length = body.len();
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}"
    )
}

/// Collects the `N` of every `doc-N` document string in a request body.
fn doc_ids(body: &str) -> Vec<usize> {
    let mut ids = Vec::new();
    let mut rest = body;
    while let Some(position) = rest.find("doc-") {
        let after = &rest[position + 4..];
        let end = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        if end > 0 {
            if let Ok(id) = after[..end].parse::<usize>() {
                ids.push(id);
            }
        }
        rest = after;
    }
    ids
}

/// Replies with one result per document, in reverse order, scoring `doc-N` with N.
fn scores_reversed(_batch: usize, body: &str) -> String {
    let ids = doc_ids(body);
    let mut items: Vec<String> = Vec::with_capacity(ids.len());
    for (index, id) in ids.iter().enumerate().rev() {
        items.push(format!("{{\"index\":{index},\"relevance_score\":{id}}}"));
    }
    http_response("200 OK", &format!("{{\"results\":[{}]}}", items.join(",")))
}

fn server_error(_batch: usize, _body: &str) -> String {
    http_response("500 Internal Server Error", "{\"error\":\"boom\"}")
}

fn not_json(_batch: usize, _body: &str) -> String {
    http_response("200 OK", "this is not json")
}

/// Leaves the highest document index out of the results.
fn missing_index(_batch: usize, body: &str) -> String {
    let count = doc_ids(body).len().saturating_sub(1);
    let items: Vec<String> = (0..count)
        .map(|index| format!("{{\"index\":{index},\"relevance_score\":1.0}}"))
        .collect();
    http_response("200 OK", &format!("{{\"results\":[{}]}}", items.join(",")))
}

fn rerank_client(url: &str, model: Option<&str>, timeout_secs: u64) -> RerankClient {
    RerankClient {
        url: url.to_string(),
        model: model.map(|model| model.to_string()),
        timeout_secs,
    }
}

#[test]
fn rerank_returns_scores_in_document_order() {
    let server = FakeServer::start(1, scores_reversed);
    let client = rerank_client(&server.url, None, 5);

    let scores = client
        .score("what is up", &["doc-0", "doc-1", "doc-2"])
        .expect("rerank succeeds against the fake server");

    assert_eq!(scores, vec![0.0f32, 1.0, 2.0]);

    let requests = server.recorded();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].request_line, "POST /v1/rerank HTTP/1.1");
    assert!(
        requests[0].body.contains("\"query\""),
        "body must carry the query, got {}",
        requests[0].body
    );
    assert!(requests[0].body.contains("what is up"));
    assert_eq!(doc_ids(&requests[0].body), vec![0, 1, 2]);
}

#[test]
fn rerank_strips_a_trailing_slash_from_the_url() {
    let server = FakeServer::start(1, scores_reversed);
    let client = rerank_client(&format!("{}/", server.url), None, 5);

    let scores = client.score("q", &["doc-7"]).expect("rerank succeeds");

    assert_eq!(scores, vec![7.0f32]);
    assert_eq!(server.recorded()[0].request_line, "POST /v1/rerank HTTP/1.1");
}

#[test]
fn rerank_sends_the_model_when_configured() {
    let server = FakeServer::start(1, scores_reversed);
    let client = rerank_client(&server.url, Some("tiny-rerank"), 5);

    client.score("q", &["doc-1"]).expect("rerank succeeds");

    let body = server.recorded()[0].body.clone();
    assert!(body.contains("\"model\""), "expected a model field, got {body}");
    assert!(body.contains("tiny-rerank"));
}

#[test]
fn rerank_reports_http_errors() {
    let server = FakeServer::start(1, server_error);
    let client = rerank_client(&server.url, None, 5);

    let result = client.score("q", &["doc-0", "doc-1"]);

    assert!(result.is_err(), "a 500 response must be an error, got {result:?}");
}

#[test]
fn rerank_reports_bad_json() {
    let server = FakeServer::start(1, not_json);
    let client = rerank_client(&server.url, None, 5);

    let result = client.score("q", &["doc-0"]);

    assert!(result.is_err(), "a non-JSON body must be an error, got {result:?}");
}

#[test]
fn rerank_reports_a_missing_index() {
    let server = FakeServer::start(1, missing_index);
    let client = rerank_client(&server.url, None, 5);

    let result = client.score("q", &["doc-0", "doc-1", "doc-2"]);

    assert!(
        result.is_err(),
        "a result set without every index must be an error, got {result:?}"
    );
}

#[test]
fn rerank_batches_long_document_lists() {
    // Room for more requests than a 64-document batch size needs, so a smaller
    // (still legal) batch size is served too and can be counted.
    let server = FakeServer::start(8, scores_reversed);
    let client = rerank_client(&server.url, None, 10);

    let owned: Vec<String> = (0..130).map(|index| format!("doc-{index}")).collect();
    let docs: Vec<&str> = owned.iter().map(|doc| doc.as_str()).collect();

    let scores = client.score("q", &docs).expect("rerank succeeds");

    let expected: Vec<f32> = (0..130).map(|index| index as f32).collect();
    assert_eq!(scores, expected, "scores must keep the original document order");

    let requests = server.recorded();
    assert!(
        requests.len() > 1,
        "130 documents must be batched, got {} request(s)",
        requests.len()
    );
    let mut sent = 0usize;
    for request in &requests {
        let ids = doc_ids(&request.body);
        assert!(ids.len() <= 64, "batch of {} documents exceeds 64", ids.len());
        sent += ids.len();
    }
    assert_eq!(sent, 130, "every document must be sent exactly once");
}

#[test]
fn rerank_without_documents_makes_no_request() {
    let server = FakeServer::start(0, scores_reversed);
    let client = rerank_client(&server.url, None, 5);

    let scores = client.score("q", &[]).expect("rerank succeeds");

    assert!(scores.is_empty());
    assert_eq!(server.request_count(), 0, "no documents means no request");
}

// ---------------------------------------------------------------------------
// select
// ---------------------------------------------------------------------------

#[test]
fn select_respects_the_token_budget() {
    let chunks = vec![
        sized_chunk(1, 10),
        sized_chunk(2, 10),
        sized_chunk(3, 10),
        sized_chunk(4, 10),
    ];
    let scores = vec![0.1f32, 0.9, 0.5, 0.2];

    assert_eq!(select(&chunks, &scores, 10, &[]), vec![1]);
    assert_eq!(select(&chunks, &scores, 20, &[]), vec![1, 2]);
    // An exact fit is still a fit (sum <= budget).
    assert_eq!(select(&chunks, &scores, 30, &[]), vec![1, 2, 3]);
    assert_eq!(select(&chunks, &scores, 40, &[]), vec![0, 1, 2, 3]);
    assert!(select(&chunks, &scores, 0, &[]).is_empty());
}

#[test]
fn select_breaks_ties_by_lower_index() {
    let chunks = vec![sized_chunk(1, 10), sized_chunk(2, 10), sized_chunk(3, 10)];
    let scores = vec![0.5f32, 0.5, 0.5];

    assert_eq!(select(&chunks, &scores, 10, &[]), vec![0]);
    assert_eq!(select(&chunks, &scores, 20, &[]), vec![0, 1]);
}

#[test]
fn select_takes_always_first_in_the_given_order() {
    let chunks = vec![
        sized_chunk(1, 10),
        sized_chunk(2, 10),
        sized_chunk(3, 10),
        sized_chunk(4, 10),
    ];
    let scores = vec![0.9f32, 0.8, 0.7, 0.1];

    // The low-scoring first chunk is taken up front, leaving room for the two best.
    assert_eq!(select(&chunks, &scores, 30, &[3]), vec![0, 1, 3]);

    let small = vec![sized_chunk(1, 10), sized_chunk(2, 10), sized_chunk(3, 10)];
    let flat = vec![0.0f32, 0.0, 0.0];
    // Only the first always index fits, so the given order decides.
    assert_eq!(select(&small, &flat, 15, &[2, 1]), vec![2]);
    assert_eq!(select(&small, &flat, 15, &[1, 2]), vec![1]);
    // Duplicates and out-of-range indices are skipped.
    assert_eq!(select(&small, &flat, 10, &[1, 1, 42, 2]), vec![1]);
}

#[test]
fn select_skips_an_always_chunk_that_does_not_fit() {
    let chunks = vec![sized_chunk(1, 100), sized_chunk(2, 10)];
    let scores = vec![1.0f32, 0.0];

    assert_eq!(select(&chunks, &scores, 50, &[0]), vec![1]);
}

#[test]
fn select_skips_a_too_big_chunk_and_takes_smaller_ones() {
    let chunks = vec![sized_chunk(1, 100), sized_chunk(2, 10), sized_chunk(3, 10)];
    let scores = vec![0.9f32, 0.5, 0.4];

    assert_eq!(select(&chunks, &scores, 20, &[]), vec![1, 2]);
}

#[test]
fn select_treats_nan_as_the_lowest_score() {
    let chunks = vec![sized_chunk(1, 10), sized_chunk(2, 10)];

    assert_eq!(select(&chunks, &[f32::NAN, 0.1], 10, &[]), vec![1]);
    assert_eq!(select(&chunks, &[0.1, f32::NAN], 10, &[]), vec![0]);
    assert_eq!(select(&chunks, &[f32::NAN, f32::NAN], 10, &[]), vec![0]);
    assert_eq!(select(&chunks, &[f32::NAN, f32::NAN], 20, &[]), vec![0, 1]);
}

#[test]
fn select_treats_missing_scores_as_lowest() {
    let chunks = vec![sized_chunk(1, 10), sized_chunk(2, 10), sized_chunk(3, 10)];

    assert_eq!(select(&chunks, &[0.1f32, 0.9], 20, &[]), vec![0, 1]);
    assert_eq!(select(&chunks, &[0.1f32, 0.9], 30, &[]), vec![0, 1, 2]);
    // No scores at all: everything ranks lowest, ties fall back to the index.
    assert_eq!(select(&chunks, &[], 10, &[]), vec![0]);
}

#[test]
fn select_returns_ascending_indices_without_duplicates() {
    let chunks: Vec<Chunk> = (1..=5).map(|line| sized_chunk(line, 10)).collect();
    let scores = vec![0.05f32, 0.9, 0.4, 0.2, 0.7];

    let selected = select(&chunks, &scores, 40, &[2, 2, 4]);

    assert_eq!(selected, vec![1, 2, 3, 4]);
    assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn select_on_empty_input_is_empty() {
    assert!(select(&[], &[], 100, &[]).is_empty());
    assert!(select(&[], &[], 100, &[0, 1]).is_empty());
}

// ---------------------------------------------------------------------------
// select: error_chunks
// ---------------------------------------------------------------------------

#[test]
fn error_chunks_matches_whole_words_only() {
    let texts = [
        "errors_total 42",                    // suffix: no
        "terror strikes the parser",          // prefix: no
        "Error: something broke",             // yes
        "the request FAILED hard",            // yes
        "warning: panicked at x",             // yes
        "Traceback (most recent call last):", // yes
        "fatal: not a git repository",        // yes
        "an Exception occurred",              // yes
        "_error in here",                     // underscore counts as a word char: no
        "error_code = 5",                     // no
        "there were three errors",            // no
        "ERROR",                              // yes
        "prefailure mode",                    // no
        "failed",                             // yes
        "error and failed and fatal",         // yes, once
        "panic!",                             // yes
        "failure",                            // yes
    ];
    let chunks: Vec<Chunk> = texts
        .iter()
        .enumerate()
        .map(|(index, text)| chunk(index + 1, index + 1, *text))
        .collect();

    assert_eq!(
        error_chunks(&chunks),
        vec![2, 3, 4, 5, 6, 7, 11, 13, 14, 15, 16]
    );
    assert!(error_chunks(&[]).is_empty());
}

// ---------------------------------------------------------------------------
// select: render
// ---------------------------------------------------------------------------

fn sample_chunks() -> Vec<Chunk> {
    vec![
        chunk(1, 2, "line one\nline two"),
        chunk(3, 3, "line three"),
        chunk(4, 5, "line four\nline five"),
    ]
}

#[test]
fn render_marks_omitted_ranges_around_selected_chunks() {
    let chunks = sample_chunks();

    let only_first = render(&chunks, &[0], 5, "HDR");
    assert_eq!(
        only_first,
        format!("HDR\n1\tline one\n2\tline two\n{} [lines 3-5 omitted]", ELLIPSIS)
    );

    let only_last = render(&chunks, &[2], 5, "HDR");
    assert_eq!(
        only_last,
        format!("HDR\n{} [lines 1-3 omitted]\n4\tline four\n5\tline five", ELLIPSIS)
    );

    let gap = render(&chunks, &[0, 2], 5, "HDR");
    assert_eq!(
        gap,
        format!(
            "HDR\n1\tline one\n2\tline two\n{} [line 3 omitted]\n4\tline four\n5\tline five",
            ELLIPSIS
        )
    );
}

#[test]
fn render_writes_selected_lines_in_ascending_order() {
    let chunks = sample_chunks();

    let everything = render(&chunks, &[2, 0, 1], 5, "H");

    assert_eq!(
        everything,
        "H\n1\tline one\n2\tline two\n3\tline three\n4\tline four\n5\tline five"
    );
}

#[test]
fn render_without_a_selection_marks_the_whole_range() {
    let chunks = sample_chunks();
    assert_eq!(
        render(&chunks, &[], 5, "H"),
        format!("H\n{} [lines 1-5 omitted]", ELLIPSIS)
    );

    let offset = vec![chunk(10, 12, "a\nb\nc")];
    assert_eq!(
        render(&offset, &[], 12, "H"),
        format!("H\n{} [lines 10-12 omitted]", ELLIPSIS)
    );
    assert_eq!(render(&offset, &[0], 12, "H"), "H\n10\ta\n11\tb\n12\tc");
}

#[test]
fn render_keeps_blank_lines_inside_a_chunk() {
    let chunks = vec![chunk(1, 3, "a\n\nb")];
    assert_eq!(render(&chunks, &[0], 3, "H"), "H\n1\ta\n2\t\n3\tb");
}

// ---------------------------------------------------------------------------
// store: save
// ---------------------------------------------------------------------------

fn file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .expect("file name")
        .to_string()
}

fn raw_sibling(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .expect("file stem");
    path.with_file_name(format!("{stem}.raw.txt"))
}

fn all_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("read store dir")
        .map(|entry| entry.expect("dir entry").file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn txt_names(dir: &Path) -> Vec<String> {
    all_names(dir)
        .into_iter()
        .filter(|name| name.ends_with(".txt") && !name.ends_with(".raw.txt"))
        .collect()
}

fn set_mtime(path: &Path, seconds_ago: u64) {
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open file to set its mtime");
    let when = SystemTime::now() - Duration::from_secs(seconds_ago);
    file.set_modified(when).expect("set modification time");
}

#[test]
fn save_names_files_after_the_raw_sha256() {
    let dir = tempfile::tempdir().expect("tempdir");

    // SHA-256 of the empty string and of "abc", first 16 hex chars.
    let empty = save(dir.path(), "cleaned", "").expect("save empty raw");
    assert_eq!(file_name(&empty), "e3b0c44298fc1c14.txt");
    assert_eq!(empty.parent().expect("parent"), dir.path());

    let abc = save(dir.path(), "", "abc").expect("save abc");
    assert_eq!(file_name(&abc), "ba7816bf8f01cfea.txt");
    assert_eq!(abc.parent().expect("parent"), dir.path());

    // The name comes from the raw text, not from the cleaned text.
    let again = save(dir.path(), "other cleaned text", "abc").expect("save abc again");
    assert_eq!(file_name(&again), "ba7816bf8f01cfea.txt");
}

#[test]
fn save_writes_raw_only_when_it_differs_from_cleaned() {
    let dir = tempfile::tempdir().expect("tempdir");

    let identical = save(dir.path(), "same text", "same text").expect("save identical");
    assert_eq!(
        fs::read_to_string(&identical).expect("read cleaned"),
        "same text"
    );
    assert!(
        !raw_sibling(&identical).exists(),
        "no .raw.txt when raw == cleaned"
    );
    assert_eq!(all_names(dir.path()).len(), 1);

    let different = save(dir.path(), "cleaned text", "raw text").expect("save different");
    assert_eq!(
        fs::read_to_string(&different).expect("read cleaned"),
        "cleaned text"
    );
    let raw = raw_sibling(&different);
    assert!(raw.exists(), ".raw.txt written when raw != cleaned");
    assert_eq!(fs::read_to_string(&raw).expect("read raw"), "raw text");
    assert_eq!(all_names(dir.path()).len(), 3);
}

#[test]
fn save_is_idempotent() {
    let dir = tempfile::tempdir().expect("tempdir");

    let first = save(dir.path(), "cleaned", "raw").expect("first save");
    let second = save(dir.path(), "cleaned", "raw").expect("second save");

    assert_eq!(first, second);
    assert_eq!(fs::read_to_string(&first).expect("read cleaned"), "cleaned");
    assert_eq!(
        fs::read_to_string(raw_sibling(&first)).expect("read raw"),
        "raw"
    );
    assert_eq!(all_names(dir.path()).len(), 2);
}

#[test]
fn save_creates_missing_directories() {
    let dir = tempfile::tempdir().expect("tempdir");
    let nested = dir.path().join("nested").join("store");

    let path = save(&nested, "cleaned", "raw").expect("save into a new dir");

    assert!(nested.is_dir());
    assert!(path.exists());
    assert_eq!(path.parent().expect("parent"), nested.as_path());
}

// ---------------------------------------------------------------------------
// store: prune
// ---------------------------------------------------------------------------

#[test]
fn prune_missing_directory_is_ok() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("does-not-exist");

    prune(&missing, 10, None).expect("pruning a missing dir is Ok");
}

#[test]
fn prune_keeps_max_files_and_ignores_raw_siblings_in_the_count() {
    let dir = tempfile::tempdir().expect("tempdir");
    for index in 0..3 {
        save(
            dir.path(),
            &format!("cleaned {index}"),
            &format!("raw {index}"),
        )
        .expect("save");
    }

    assert_eq!(txt_names(dir.path()).len(), 3);
    assert_eq!(all_names(dir.path()).len(), 6);

    prune(dir.path(), 3, None).expect("prune ok");

    assert_eq!(
        all_names(dir.path()).len(),
        6,
        "exactly max_files entries are stored, so nothing is removed"
    );
}

#[test]
fn prune_keeps_newest_and_deletes_raw_siblings() {
    let dir = tempfile::tempdir().expect("tempdir");

    let oldest = save(dir.path(), "oldest cleaned", "oldest raw").expect("save oldest");
    let older = save(dir.path(), "older cleaned", "older raw").expect("save older");
    // cleaned == raw, so no .raw.txt sibling for this one.
    let newer = save(dir.path(), "newer text", "newer text").expect("save newer");
    let newest = save(dir.path(), "newest cleaned", "newest raw").expect("save newest");

    set_mtime(&oldest, 4_000);
    set_mtime(&raw_sibling(&oldest), 4_000);
    set_mtime(&older, 3_000);
    set_mtime(&raw_sibling(&older), 3_000);
    set_mtime(&newer, 2_000);
    set_mtime(&newest, 1_000);
    set_mtime(&raw_sibling(&newest), 1_000);

    assert_eq!(txt_names(dir.path()).len(), 4);
    assert_eq!(all_names(dir.path()).len(), 7);

    prune(dir.path(), 2, None).expect("prune ok");

    assert!(!oldest.exists(), "the oldest .txt is pruned");
    assert!(
        !raw_sibling(&oldest).exists(),
        "the oldest .raw.txt goes with its .txt"
    );
    assert!(!older.exists(), "the second oldest .txt is pruned");
    assert!(!raw_sibling(&older).exists(), "and its .raw.txt as well");
    assert!(newer.exists(), "the surviving entry stays");
    assert!(newest.exists(), "the newest entry stays");
    assert!(
        raw_sibling(&newest).exists(),
        "a surviving entry keeps its .raw.txt"
    );

    let remaining = txt_names(dir.path());
    assert_eq!(remaining.len(), 2);
    assert!(remaining.contains(&file_name(&newest)));
    assert!(remaining.contains(&file_name(&newer)));
    assert_eq!(all_names(dir.path()).len(), 3);
}

#[test]
fn prune_never_deletes_the_kept_file() {
    let dir = tempfile::tempdir().expect("tempdir");

    let kept = save(dir.path(), "kept cleaned", "kept raw").expect("save kept");
    let next = save(dir.path(), "next cleaned", "next raw").expect("save next");
    let later = save(dir.path(), "later cleaned", "later raw").expect("save later");
    let newest = save(dir.path(), "newest cleaned", "newest raw").expect("save newest");

    set_mtime(&kept, 4_000);
    set_mtime(&raw_sibling(&kept), 4_000);
    set_mtime(&next, 3_000);
    set_mtime(&raw_sibling(&next), 3_000);
    set_mtime(&later, 2_000);
    set_mtime(&raw_sibling(&later), 2_000);
    set_mtime(&newest, 1_000);
    set_mtime(&raw_sibling(&newest), 1_000);

    prune(dir.path(), 2, Some(kept.as_path())).expect("prune ok");

    assert!(
        kept.exists(),
        "the kept file survives even though it is the oldest"
    );
    assert!(
        raw_sibling(&kept).exists(),
        "the kept file keeps its .raw.txt sibling"
    );
    assert!(newest.exists(), "the newest file stays");
    assert!(!next.exists(), "the next oldest is pruned");
    assert!(
        !raw_sibling(&next).exists(),
        "the pruned file takes its .raw.txt with it"
    );
    assert!(!later.exists(), "pruning continues until max_files remain");
    assert_eq!(txt_names(dir.path()).len(), 2);
}

#[test]
fn prune_breaks_mtime_ties_by_file_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let alpha = dir.path().join("alpha.txt");
    let bravo = dir.path().join("bravo.txt");
    let charlie = dir.path().join("charlie.txt");
    // Every file gets the exact same modification time, so only the name decides.
    let when = SystemTime::now() - Duration::from_secs(1_000);

    for path in [alpha.as_path(), bravo.as_path(), charlie.as_path()] {
        fs::write(path, "cleaned").expect("write .txt");
        let file = fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open file to set its mtime");
        file.set_modified(when)
            .expect("set the same modification time");
    }

    prune(dir.path(), 2, None).expect("prune ok");

    assert!(
        !alpha.exists(),
        "with equal mtimes the smallest name is treated as the oldest"
    );
    assert!(bravo.exists(), "the remaining files survive");
    assert!(charlie.exists(), "the remaining files survive");
    assert_eq!(txt_names(dir.path()).len(), 2);
}

#[test]
fn prune_right_after_saving_keeps_max_files_entries() {
    let dir = tempfile::tempdir().expect("tempdir");
    let max_files = 3usize;

    let mut saved = Vec::new();
    for index in 0..=max_files {
        saved.push(
            save(
                dir.path(),
                &format!("cleaned {index}"),
                &format!("raw {index}"),
            )
            .expect("save"),
        );
    }
    assert_eq!(txt_names(dir.path()).len(), max_files + 1);
    assert_eq!(all_names(dir.path()).len(), 2 * (max_files + 1));

    let newest = saved.last().expect("last saved path").clone();
    prune(dir.path(), max_files, Some(newest.as_path())).expect("prune ok");

    assert_eq!(
        txt_names(dir.path()).len(),
        max_files,
        "exactly max_files .txt files remain"
    );
    assert!(newest.exists(), "the file saved last is kept");
    assert_eq!(
        all_names(dir.path()).len(),
        2 * max_files,
        "the pruned file took its .raw.txt with it"
    );
}
