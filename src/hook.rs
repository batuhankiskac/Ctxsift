//! Claude Code PostToolUse hook. See docs/SPEC.md, section "hook".
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::{Map, Value};

use crate::Config;
use crate::est_tokens;
use crate::reduce::{Source, reduce};
use crate::score::Scorer;

/// Set to `1` to disable the hook completely.
const DISABLE_VAR: &str = "CTXSIFT_DISABLE";
/// Set to a file path to append one JSON line per reduction attempt.
const LOG_VAR: &str = "CTXSIFT_LOG";
const EVENT: &str = "PostToolUse";
/// Bytes read from the end of the transcript: enough for the last few turns.
const TRANSCRIPT_WINDOW: u64 = 256 * 1024;
/// Transcript lines longer than this are skipped without parsing.
const TRANSCRIPT_MAX_LINE: usize = 1024 * 1024;
/// Characters of the latest user question used as a query.
const QUESTION_CHARS: usize = 500;
/// Separator between the query parts.
const QUERY_JOINER: &str = " — ";
/// Highest line number accepted from a `Read` response.
const MAX_START_LINE: u64 = 1_000_000_000;

/// Returns the JSON to print on stdout, or None to leave the tool output unchanged.
pub fn handle(input: &str, cfg: &Config, scorer: &dyn Scorer) -> anyhow::Result<Option<String>> {
    if disabled() {
        return Ok(None);
    }

    // A payload we cannot read is a payload we leave alone: this must never break the agent.
    let Ok(payload) = serde_json::from_str::<Value>(input) else {
        return Ok(None);
    };
    let Some(tool_name) = payload.get("tool_name").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(response) = payload.get("tool_response") else {
        return Ok(None);
    };
    let tool_input = payload.get("tool_input").and_then(Value::as_object);
    let transcript = payload.get("transcript_path").and_then(Value::as_str);

    let updated = match tool_name {
        "Bash" => reduce_bash(response, tool_input, transcript, cfg, scorer)?,
        "Read" => reduce_read(response, transcript, cfg, scorer)?,
        "WebFetch" => reduce_web_fetch(response, tool_input, cfg, scorer)?,
        _ => return Ok(None),
    };
    let Some(updated) = updated else {
        return Ok(None);
    };

    let mut specific = Map::new();
    specific.insert("hookEventName".to_string(), Value::String(EVENT.to_string()));
    specific.insert("updatedToolOutput".to_string(), Value::Object(updated));
    let mut wrapper = Map::new();
    wrapper.insert("hookSpecificOutput".to_string(), Value::Object(specific));

    Ok(Some(
        serde_json::to_string(&Value::Object(wrapper)).context("cannot serialize the hook output")?,
    ))
}

fn disabled() -> bool {
    std::env::var(DISABLE_VAR).is_ok_and(|value| value.trim() == "1")
}

/// Appends one JSON line to `$CTXSIFT_LOG`. Every failure is silent: logging must never
/// change the hook's result.
fn log_attempt(tool: &str, total_tokens: usize, kept_tokens: usize, reduced: bool) {
    let Ok(path) = std::env::var(LOG_VAR) else {
        return;
    };
    let path = path.trim();
    if path.is_empty() {
        return;
    }

    let mut record = Map::new();
    record.insert("tool".to_string(), Value::String(tool.to_string()));
    record.insert("total_tokens".to_string(), Value::from(total_tokens));
    record.insert("kept_tokens".to_string(), Value::from(kept_tokens));
    record.insert("reduced".to_string(), Value::Bool(reduced));
    let Ok(mut line) = serde_json::to_string(&Value::Object(record)) else {
        return;
    };
    line.push('\n');

    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        // The whole line goes out in one write call, so concurrent readers see whole lines.
        let _ = file.write_all(line.as_bytes());
    }
}

/// Reduces one field, logging the attempt, and returns the replacement when it was reduced.
fn reduce_logged(
    tool: &str,
    text: &str,
    query: &str,
    source: &Source,
    cfg: &Config,
    scorer: &dyn Scorer,
) -> anyhow::Result<Option<String>> {
    let total_tokens = est_tokens(text);
    match reduce(text, query, source, cfg, scorer) {
        Ok(reduced) => {
            log_attempt(tool, total_tokens, reduced.kept_tokens, reduced.reduced);
            Ok(reduced.reduced.then_some(reduced.text))
        }
        // A failed reduction is logged as not reduced, then reported as before.
        Err(err) => {
            log_attempt(tool, total_tokens, total_tokens, false);
            Err(err)
        }
    }
}

/// `Bash`: reduce `stdout`, and `stderr` only when it alone is above the threshold.
fn reduce_bash(
    response: &Value,
    tool_input: Option<&Map<String, Value>>,
    transcript: Option<&str>,
    cfg: &Config,
    scorer: &dyn Scorer,
) -> anyhow::Result<Option<Map<String, Value>>> {
    let Some(fields) = response.as_object() else {
        return Ok(None);
    };
    if fields.get("isImage").and_then(Value::as_bool).unwrap_or(false) {
        return Ok(None);
    }
    let Some(stdout) = fields.get("stdout").and_then(Value::as_str) else {
        return Ok(None);
    };
    let stderr = fields.get("stderr").and_then(Value::as_str);

    // Cheap first: output that cannot be reduced must not cost a transcript read.
    let stdout_tokens = est_tokens(stdout);
    let stderr_tokens = stderr.map(est_tokens);
    let reduce_stdout = stdout_tokens >= cfg.threshold_tokens;
    let reduce_stderr = stderr_tokens.is_some_and(|tokens| tokens >= cfg.threshold_tokens);
    if !reduce_stdout && !reduce_stderr {
        log_attempt("Bash", stdout_tokens, stdout_tokens, false);
        return Ok(None);
    }

    let description = tool_input
        .and_then(|input| input.get("description"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let question = latest_user_question(transcript);
    let query = join_query(&[description, &question]);

    let mut updated = fields.clone();
    let mut changed = false;

    if reduce_stdout {
        if let Some(text) = reduce_logged("Bash", stdout, &query, &Source::Output, cfg, scorer)? {
            updated.insert("stdout".to_string(), Value::String(text));
            changed = true;
        }
    } else {
        log_attempt("Bash", stdout_tokens, stdout_tokens, false);
    }

    // stderr earns its own line only when it was reduced on its own.
    if reduce_stderr {
        if let Some(stderr) = stderr {
            if let Some(text) = reduce_logged("Bash", stderr, &query, &Source::Output, cfg, scorer)? {
                updated.insert("stderr".to_string(), Value::String(text));
                changed = true;
            }
        }
    }

    Ok(changed.then_some(updated))
}

/// `Read`: reduce `file.content`, line numbers keep referring to the file itself.
fn reduce_read(
    response: &Value,
    transcript: Option<&str>,
    cfg: &Config,
    scorer: &dyn Scorer,
) -> anyhow::Result<Option<Map<String, Value>>> {
    let Some(fields) = response.as_object() else {
        return Ok(None);
    };
    if fields.get("type").and_then(Value::as_str) != Some("text") {
        return Ok(None);
    }
    let Some(file) = fields.get("file").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(path) = file.get("filePath").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(content) = file.get("content").and_then(Value::as_str) else {
        return Ok(None);
    };

    // Cheap first: a small read must not cost a transcript read.
    let total_tokens = est_tokens(content);
    if total_tokens < cfg.threshold_tokens {
        log_attempt("Read", total_tokens, total_tokens, false);
        return Ok(None);
    }

    // A missing start line means the file was read from the top; 0 and absurd values are clamped.
    let start_line = file
        .get("startLine")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .clamp(1, MAX_START_LINE) as usize;

    let query = latest_user_question(transcript);
    let source = Source::File {
        path: PathBuf::from(path),
        start_line,
    };
    let Some(text) = reduce_logged("Read", content, &query, &source, cfg, scorer)? else {
        return Ok(None);
    };

    let mut updated_file = file.clone();
    updated_file.insert("content".to_string(), Value::String(text));
    let mut updated = fields.clone();
    updated.insert("file".to_string(), Value::Object(updated_file));
    Ok(Some(updated))
}

/// `WebFetch`: reduce `result`, queried with the prompt the page was fetched for.
fn reduce_web_fetch(
    response: &Value,
    tool_input: Option<&Map<String, Value>>,
    cfg: &Config,
    scorer: &dyn Scorer,
) -> anyhow::Result<Option<Map<String, Value>>> {
    let Some(fields) = response.as_object() else {
        return Ok(None);
    };
    let Some(result) = fields.get("result").and_then(Value::as_str) else {
        return Ok(None);
    };
    let total_tokens = est_tokens(result);
    if total_tokens < cfg.threshold_tokens {
        log_attempt("WebFetch", total_tokens, total_tokens, false);
        return Ok(None);
    }
    let prompt = tool_input
        .and_then(|input| input.get("prompt"))
        .and_then(Value::as_str)
        .unwrap_or_default();

    let Some(text) = reduce_logged("WebFetch", result, prompt, &Source::Output, cfg, scorer)? else {
        return Ok(None);
    };

    let mut updated = fields.clone();
    updated.insert("result".to_string(), Value::String(text));
    Ok(Some(updated))
}

/// The text of the last user message in the transcript tail, or an empty string.
fn latest_user_question(transcript: Option<&str>) -> String {
    let Some(path) = transcript else {
        return String::new();
    };
    let Ok(tail) = transcript_tail(Path::new(path)) else {
        return String::new();
    };

    for line in tail.lines().rev() {
        if line.trim().is_empty() || line.len() > TRANSCRIPT_MAX_LINE {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if entry.get("type").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let Some(content) = entry.get("message").and_then(|message| message.get("content")) else {
            continue;
        };
        if let Some(text) = message_text(content) {
            return tail_chars(&text, QUESTION_CHARS);
        }
    }
    String::new()
}

/// The last `TRANSCRIPT_WINDOW` bytes of a JSONL file, starting on a line boundary.
fn transcript_tail(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(TRANSCRIPT_WINDOW);
    if start > 0 {
        file.seek(SeekFrom::Start(start))?;
    }

    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    // Seeked into the middle of a line: everything up to the first newline is a fragment.
    let body: &[u8] = if start > 0 {
        match bytes.iter().position(|&byte| byte == b'\n') {
            Some(newline) => &bytes[newline + 1..],
            None => &[],
        }
    } else {
        &bytes
    };
    Ok(String::from_utf8_lossy(body).into_owned())
}

/// A user message content is either a string or an array of blocks; only text blocks count.
fn message_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => {
            let mut parts: Vec<&str> = Vec::new();
            for block in blocks {
                let Some(block) = block.as_object() else {
                    continue;
                };
                if block.get("type").and_then(Value::as_str) != Some("text") {
                    continue;
                }
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    parts.push(text);
                }
            }
            (!parts.is_empty()).then(|| parts.join("\n"))
        }
        _ => None,
    }
}

/// Keeps the last `max_chars` characters, so the tail of a long question survives.
fn tail_chars(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let start = chars.len().saturating_sub(max_chars);
    chars[start..].iter().copied().collect()
}

fn join_query(parts: &[&str]) -> String {
    let kept: Vec<&str> = parts
        .iter()
        .map(|part| part.trim())
        .filter(|part| !part.is_empty())
        .collect();
    kept.join(QUERY_JOINER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::LexicalScorer;

    fn config(store_dir: &Path) -> Config {
        // `handle` honours this variable, and it would quietly turn every expectation below into `None`.
        assert!(!disabled(), "CTXSIFT_DISABLE must not be set in the test environment");
        Config {
            threshold_tokens: 20,
            budget_tokens: 100,
            chunk_tokens: 40,
            rerank_url: None,
            rerank_model: None,
            rerank_max_docs: 48,
            max_input_bytes: 8 * 1024 * 1024,
            store_dir: store_dir.to_path_buf(),
        }
    }

    fn log_text() -> String {
        let lines: Vec<String> = (1..=200)
            .map(|n| format!("line {n}: request {n} handled in {} ms", n * 3))
            .collect();
        lines.join("\n")
    }

    fn hook_output(json: &str) -> Value {
        serde_json::from_str(json).unwrap_or_else(|err| panic!("not JSON ({err}): {json}"))
    }

    fn bash_payload(stdout: &str, description: &str, transcript: Option<&Path>) -> String {
        serde_json::json!({
            "tool_name": "Bash",
            "tool_input": {"command": "make", "description": description},
            "tool_response": {
                "stdout": stdout,
                "stderr": "",
                "interrupted": false,
                "isImage": false,
                "noOutputExpected": false,
            },
            "transcript_path": transcript.map(|path| path.to_string_lossy().into_owned()),
        })
        .to_string()
    }

    fn reduced_stdout(json: &str) -> String {
        let value = hook_output(json);
        value["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
            .as_str()
            .expect("stdout stays a string")
            .to_string()
    }

    #[test]
    fn unhandled_tools_and_payloads_are_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let scorer = LexicalScorer;

        assert!(handle("not json at all", &cfg, &scorer).unwrap().is_none());
        assert!(handle("{}", &cfg, &scorer).unwrap().is_none());
        assert!(
            handle(r#"{"tool_name":"Grep","tool_response":{}}"#, &cfg, &scorer)
                .unwrap()
                .is_none()
        );
        assert!(
            handle(r#"{"tool_name":"Bash","tool_response":{}}"#, &cfg, &scorer)
                .unwrap()
                .is_none(),
            "a missing stdout field is not handled"
        );
    }

    #[test]
    fn bash_output_is_reduced_and_other_fields_survive() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let scorer = LexicalScorer;
        let input = serde_json::json!({
            "tool_name": "Bash",
            "tool_input": {"command": "make", "description": "run the build"},
            "tool_response": {
                "stdout": log_text(),
                "stderr": "warning: unused variable\n",
                "interrupted": false,
                "isImage": false,
                "noOutputExpected": false,
            },
            "transcript_path": "/nonexistent/transcript.jsonl",
        })
        .to_string();

        let json = handle(&input, &cfg, &scorer).unwrap().expect("should reduce");
        let value = hook_output(&json);
        let specific = &value["hookSpecificOutput"];

        assert_eq!(specific["hookEventName"], "PostToolUse");
        let output = &specific["updatedToolOutput"];
        assert_eq!(output["interrupted"], false);
        assert_eq!(output["noOutputExpected"], false);
        assert_eq!(output["isImage"], false);
        assert_eq!(output["stderr"], "warning: unused variable\n", "stderr stays below the threshold");
        let stdout = output["stdout"].as_str().unwrap();
        assert!(stdout.contains("[ctxsift: showing ~"), "{stdout}");
        assert!(stdout.contains("run the build"), "the description is part of the query: {stdout}");
        assert!(stdout.len() < log_text().len());
    }

    #[test]
    fn image_outputs_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let input = serde_json::json!({
            "tool_name": "Bash",
            "tool_input": {},
            "tool_response": {"stdout": log_text(), "stderr": "", "isImage": true},
        })
        .to_string();

        assert!(handle(&input, &cfg, &LexicalScorer).unwrap().is_none());
    }

    #[test]
    fn read_content_is_reduced_and_other_fields_survive() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let input = serde_json::json!({
            "tool_name": "Read",
            "tool_input": {"file_path": "/src/big.log"},
            "tool_response": {
                "type": "text",
                "file": {
                    "filePath": "/src/big.log",
                    "content": log_text(),
                    "numLines": 200,
                    "startLine": 1,
                    "totalLines": 200,
                },
            },
        })
        .to_string();

        let json = handle(&input, &cfg, &LexicalScorer).unwrap().expect("should reduce");
        let value = hook_output(&json);
        let file = &value["hookSpecificOutput"]["updatedToolOutput"]["file"];

        assert_eq!(file["filePath"], "/src/big.log");
        assert_eq!(file["numLines"], 200);
        assert_eq!(file["startLine"], 1);
        assert_eq!(file["totalLines"], 200);
        let content = file["content"].as_str().unwrap();
        assert!(content.contains("/src/big.log"), "{content}");
        assert!(content.len() < log_text().len());
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none(), "file reads are not stored");
    }

    #[test]
    fn read_start_line_is_clamped() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());

        let build = |start_line: Option<u64>| {
            let mut file = serde_json::json!({
                "filePath": "/src/big.log",
                "content": log_text(),
                "numLines": 200,
                "totalLines": 200,
            });
            if let Some(line) = start_line {
                file["startLine"] = Value::from(line);
            }
            serde_json::json!({
                "tool_name": "Read",
                "tool_input": {"file_path": "/src/big.log"},
                "tool_response": {"type": "text", "file": file},
            })
            .to_string()
        };

        let first_number = |input: &str| -> String {
            let json = handle(input, &cfg, &LexicalScorer).unwrap().expect("should reduce");
            let value = hook_output(&json);
            let content = value["hookSpecificOutput"]["updatedToolOutput"]["file"]["content"]
                .as_str()
                .unwrap()
                .to_string();
            // An empty query ties every chunk, so the first chunk comes first and starts at 1.
            content.lines().nth(1).unwrap_or_default().split('\t').next().unwrap_or_default().to_string()
        };

        assert_eq!(first_number(&build(None)), "1", "a missing start line means the top of the file");
        assert_eq!(first_number(&build(Some(0))), "1", "a zero start line is clamped up to 1");
        assert_eq!(
            first_number(&build(Some(5_000_000_000))),
            MAX_START_LINE.to_string(),
            "an absurd start line is clamped down"
        );
        assert_eq!(first_number(&build(Some(100))), "100");
    }

    #[test]
    fn non_text_reads_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let input = serde_json::json!({
            "tool_name": "Read",
            "tool_input": {},
            "tool_response": {"type": "image", "file": {"content": log_text()}},
        })
        .to_string();

        assert!(handle(&input, &cfg, &LexicalScorer).unwrap().is_none());
    }

    #[test]
    fn webfetch_results_are_reduced_with_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let input = serde_json::json!({
            "tool_name": "WebFetch",
            "tool_input": {"url": "https://example.com", "prompt": "what is the retry policy"},
            "tool_response": {
                "bytes": 4000,
                "code": 200,
                "codeText": "OK",
                "result": log_text(),
                "durationMs": 12,
                "url": "https://example.com",
            },
        })
        .to_string();

        let json = handle(&input, &cfg, &LexicalScorer).unwrap().expect("should reduce");
        let value = hook_output(&json);
        let output = &value["hookSpecificOutput"]["updatedToolOutput"];

        assert_eq!(output["code"], 200);
        assert_eq!(output["url"], "https://example.com");
        assert_eq!(output["bytes"], 4000);
        let result = output["result"].as_str().unwrap();
        assert!(result.contains("what is the retry policy"), "{result}");
    }

    #[test]
    fn small_outputs_are_not_rewritten() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let input = serde_json::json!({
            "tool_name": "Bash",
            "tool_input": {},
            "tool_response": {"stdout": "ok\n", "stderr": ""},
        })
        .to_string();

        assert!(handle(&input, &cfg, &LexicalScorer).unwrap().is_none());
        // A small field also needs no transcript: this path does not even exist.
        let without_transcript = bash_payload("ok\n", "list files", Some(Path::new("/nonexistent.jsonl")));
        assert!(handle(&without_transcript, &cfg, &LexicalScorer).unwrap().is_none());
    }

    #[test]
    fn ctxsift_log_records_every_checked_field() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let log_path = dir.path().join("ctxsift.log");

        let big_read = serde_json::json!({
            "tool_name": "Read",
            "tool_input": {"file_path": "/src/big.log"},
            "tool_response": {
                "type": "text",
                "file": {
                    "filePath": "/src/big.log",
                    "content": log_text(),
                    "numLines": 200,
                    "startLine": 1,
                    "totalLines": 200,
                },
            },
        })
        .to_string();
        let tiny_bash = bash_payload("ok\n", "list files", None);

        // SAFETY: the environment is process-wide; this test sets and removes the one
        // variable it needs, and a concurrent test's log lines only add records here.
        unsafe { std::env::set_var(LOG_VAR, &log_path) };
        let reduced = handle(&big_read, &cfg, &LexicalScorer).unwrap();
        let untouched = handle(&tiny_bash, &cfg, &LexicalScorer).unwrap();
        let unhandled = handle(r#"{"tool_name":"Grep","tool_response":{}}"#, &cfg, &LexicalScorer).unwrap();
        unsafe { std::env::remove_var(LOG_VAR) };

        assert!(reduced.is_some(), "the large read is reduced");
        assert!(untouched.is_none());
        assert!(unhandled.is_none());

        let contents = std::fs::read_to_string(&log_path).expect("the log file was created");
        let records: Vec<Value> = contents
            .lines()
            .filter(|line| !line.trim().is_empty())
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .collect();
        assert!(!records.is_empty(), "nothing was logged: {contents:?}");

        let total = est_tokens(&log_text()) as u64;
        assert!(
            records.iter().any(|record| record["tool"] == "Read"
                && record["reduced"] == true
                && record["total_tokens"].as_u64() == Some(total)
                && record["kept_tokens"].as_u64().is_some_and(|kept| kept < total)),
            "{contents}"
        );
        assert!(
            records.iter().any(|record| record["tool"] == "Bash"
                && record["reduced"] == false
                && record["total_tokens"].as_u64() == Some(1)
                && record["kept_tokens"].as_u64() == Some(1)),
            "a field below the threshold is logged as unreduced: {contents}"
        );
        assert!(
            !records.iter().any(|record| record["tool"] == "Grep"),
            "unhandled tools log nothing: {contents}"
        );

        // A log path that cannot be opened must never change the hook's result.
        unsafe { std::env::set_var(LOG_VAR, dir.path().join("missing").join("ctxsift.log")) };
        let again = handle(&big_read, &cfg, &LexicalScorer).unwrap();
        unsafe { std::env::remove_var(LOG_VAR) };
        assert!(again.is_some());
    }

    #[test]
    fn the_latest_user_question_wins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("transcript.jsonl");
        let lines = [
            r#"{"type":"user","message":{"content":"first question"}}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"working on it"}]}}"#,
            r#"{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"x","content":"output"}]}}"#,
            r#"{"type":"user","message":{"content":[{"type":"text","text":"second question"}]}}"#,
        ];
        std::fs::write(&path, lines.join("\n")).unwrap();

        assert_eq!(latest_user_question(Some(path.to_str().unwrap())), "second question");
        assert_eq!(latest_user_question(None), "");
        assert_eq!(latest_user_question(Some("/nonexistent.jsonl")), "");
    }

    #[test]
    fn tool_result_only_transcripts_leave_the_question_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("transcript.jsonl");
        std::fs::write(
            &path,
            r#"{"type":"user","message":{"content":[{"type":"tool_result","content":"x"}]}}"#,
        )
        .unwrap();

        assert_eq!(latest_user_question(Some(path.to_str().unwrap())), "");
    }

    #[test]
    fn the_transcript_window_keeps_recent_turns_only() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(dir.path());
        let ancient = r#"{"type":"user","message":{"content":"ancient question"}}"#;
        let filler = format!(
            r#"{{"type":"assistant","message":{{"content":[{{"type":"text","text":"{}"}}]}}}}"#,
            "a".repeat(300 * 1024)
        );
        let recent = r#"{"type":"user","message":{"content":"recent question"}}"#;

        // The question at the top of the file is more than a window away from the end.
        let path = dir.path().join("far.jsonl");
        std::fs::write(&path, format!("{ancient}\n{filler}\n")).unwrap();
        let input = bash_payload(&log_text(), "inspect the log", Some(path.as_path()));
        let json = handle(&input, &cfg, &LexicalScorer).unwrap().expect("should reduce");
        let stdout = reduced_stdout(&json);
        assert!(stdout.contains("chosen for: \"inspect the log\""), "{stdout}");
        assert!(!stdout.contains("ancient question"), "the window ends before the old turn");

        // A recent turn is inside the window and wins.
        let path = dir.path().join("near.jsonl");
        std::fs::write(&path, format!("{ancient}\n{filler}\n{recent}\n")).unwrap();
        let input = bash_payload(&log_text(), "inspect the log", Some(path.as_path()));
        let json = handle(&input, &cfg, &LexicalScorer).unwrap().expect("should reduce");
        let stdout = reduced_stdout(&json);
        assert!(
            stdout.contains("chosen for: \"inspect the log — recent question\""),
            "{stdout}"
        );
    }

    #[test]
    fn join_query_drops_empty_parts() {
        assert_eq!(join_query(&["run the build", ""]), "run the build");
        assert_eq!(join_query(&["  ", "why did it fail"]), "why did it fail");
        assert_eq!(join_query(&["a", "b"]), "a — b");
        assert_eq!(join_query(&[]), "");
    }

    #[test]
    fn long_questions_keep_their_tail() {
        let long = format!("{}the question", "x".repeat(600));
        let tail = tail_chars(&long, QUESTION_CHARS);
        assert_eq!(tail.chars().count(), QUESTION_CHARS);
        assert!(tail.ends_with("the question"));
        assert_eq!(tail_chars("short", QUESTION_CHARS), "short");
    }
}
