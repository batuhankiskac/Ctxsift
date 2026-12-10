//! Claude Code PostToolUse hook. See docs/SPEC.md, section "hook".
use std::path::PathBuf;

use anyhow::Context;
use serde_json::{Map, Value};

use crate::Config;
use crate::est_tokens;
use crate::reduce::{Source, reduce};
use crate::score::Scorer;

/// Set to `1` to disable the hook completely.
const DISABLE_VAR: &str = "CTXSIFT_DISABLE";
const EVENT: &str = "PostToolUse";
/// Characters of the latest user question used as a query.
const QUESTION_CHARS: usize = 500;
/// Separator between the query parts.
const QUERY_JOINER: &str = " — ";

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

    let description = tool_input
        .and_then(|input| input.get("description"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let question = latest_user_question(transcript);
    let query = join_query(&[description, &question]);

    let mut updated = fields.clone();
    let mut changed = false;

    let reduced = reduce(stdout, &query, &Source::Output, cfg, scorer)?;
    if reduced.reduced {
        updated.insert("stdout".to_string(), Value::String(reduced.text));
        changed = true;
    }

    if let Some(stderr) = fields.get("stderr").and_then(Value::as_str) {
        if est_tokens(stderr) >= cfg.threshold_tokens {
            let reduced = reduce(stderr, &query, &Source::Output, cfg, scorer)?;
            if reduced.reduced {
                updated.insert("stderr".to_string(), Value::String(reduced.text));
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
    let Some(start_line) = file.get("startLine").and_then(Value::as_u64) else {
        return Ok(None);
    };

    let query = latest_user_question(transcript);
    let source = Source::File {
        path: PathBuf::from(path),
        start_line: start_line as usize,
    };
    let reduced = reduce(content, &query, &source, cfg, scorer)?;
    if !reduced.reduced {
        return Ok(None);
    }

    let mut updated_file = file.clone();
    updated_file.insert("content".to_string(), Value::String(reduced.text));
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
    let prompt = tool_input
        .and_then(|input| input.get("prompt"))
        .and_then(Value::as_str)
        .unwrap_or_default();

    let reduced = reduce(result, prompt, &Source::Output, cfg, scorer)?;
    if !reduced.reduced {
        return Ok(None);
    }

    let mut updated = fields.clone();
    updated.insert("result".to_string(), Value::String(reduced.text));
    Ok(Some(updated))
}

/// The text of the last user message in the transcript, or an empty string.
fn latest_user_question(transcript: Option<&str>) -> String {
    let Some(path) = transcript else {
        return String::new();
    };
    let Ok(contents) = std::fs::read_to_string(path) else {
        return String::new();
    };

    for line in contents.lines().rev() {
        if line.trim().is_empty() {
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
    use std::path::Path;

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
