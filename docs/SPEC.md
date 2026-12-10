# Ctxsift v0.1 specification

Ctxsift reduces large tool outputs before a coding agent's model reads them. It never rewrites or summarizes: the output is a verbatim selection of lines, with line numbers, plus a header that says where the full text is.

Pipeline: `clean` → `chunk` → `score` → `select` → `render`, driven by `reduce`, called from the `hook` (Claude Code PostToolUse) or the CLI.

Shared types live in `src/types.rs` (`Config.max_input_bytes`, default 8 MiB, env `CTXSIFT_MAX_INPUT_BYTES`): `Chunk { start_line, end_line, text }` (1-based, inclusive; `text` = lines joined with `\n`, no trailing newline), `est_tokens(s) = ceil(chars/4)`, `Config` (see the file for fields, defaults and env vars).

## clean (`src/clean.rs`)

`detect(input) -> Kind`: `Html` when the input, after leading whitespace, starts with `<!doctype html` or `<html` (case-insensitive), or contains `<body` or `<head` (case-insensitive) within its first 2000 bytes. Otherwise `Text`.

`clean(input, kind, preserve_lines) -> String`. Always, in this order:

1. `\r\n` → `\n`.
2. Remove ANSI escape sequences: CSI (`ESC [` params, ending in a byte `0x40..=0x7E`) and OSC (`ESC ]` … terminated by BEL or `ESC \`).
3. Carriage-return overwrite: within one line, keep only the text after the last `\r` (progress bars).
4. Trim trailing whitespace on every line.

If `preserve_lines` is true, stop here; the output has exactly as many lines as the input (an `Html` kind is treated as `Text` in this mode).

If `preserve_lines` is false:

5. `Html`: convert to plain text with the `html2text` crate (width 120), then apply step 4 again.
6. Collapse runs of 2 or more blank lines into one blank line. Remove leading and trailing blank lines.
7. A run of 3 or more identical consecutive non-blank lines becomes the first line followed by one line `[… previous line repeated N more times]` where N = run length − 1.

The output has no trailing newline. Empty input gives an empty string.

## chunk (`src/chunk.rs`)

`chunk(text, max_tokens, first_line) -> Vec<Chunk>`. Splits on `\n` (a trailing newline does not create an extra empty line; empty text gives no chunks). Lines are numbered from `first_line`. Consecutive lines are grouped greedily: a line is added to the current chunk if the chunk's `est_tokens` with that line (joined by `\n`) stays ≤ `max_tokens`; otherwise a new chunk starts. A blank line ends the current chunk early when the chunk has already reached at least half of `max_tokens` (the blank line stays as the last line of that chunk). A single line longer than `max_tokens` is its own chunk and is never split. Every input line belongs to exactly one chunk; chunks are in order and contiguous. `max_tokens == 0` behaves like 1.

## score (`src/score.rs`)

`tokenize(text) -> Vec<String>`: split into maximal runs of Unicode alphanumeric characters (anything else separates, including `_ - . / :`); then split each run at lowercase→uppercase boundaries (`parseHttpRequest` → `parse`, `Http`, `Request`) and at letter↔digit boundaries; lowercase everything; drop tokens of length 1. Keep duplicates, in order.

`LexicalScorer`: Okapi BM25 with k1 = 1.2, b = 0.75 over `tokenize`d docs; idf = ln(1 + (N − df + 0.5)/(df + 0.5)). Query terms are the distinct tokens of the query. Empty query, or no docs, → all zeros (`Ok(vec![0.0; docs.len()])`). Never errors.

`RerankClient`: `POST {url}/v1/rerank` (strip a trailing `/` from `url`) with JSON `{"query": q, "documents": [...], "top_n": n}` plus `"model"` when set, using `ureq` with `timeout_secs` as the global timeout. Send documents in batches of at most 64. Response: `{"results": [{"index": i, "relevance_score": s}, ...]}`; `index` is relative to the batch. Return scores in the original order. Any HTTP error, bad JSON, or a missing index → `Err`. No docs → `Ok(vec![])` without a request.

## select (`src/select.rs`)

`select(chunks, scores, budget_tokens, always) -> Vec<usize>`: first take each index in `always` (in the given order, skipping out-of-range and duplicates) if it still fits the budget; then the remaining chunks by score, highest first (ties: lower index first; NaN counts as lowest), each one only if it fits. "Fits" means the sum of `est_tokens(chunk.text)` of taken chunks stays ≤ `budget_tokens`. A chunk that does not fit is skipped and later smaller ones are still tried. Returns indices sorted ascending, no duplicates. `scores.len() != chunks.len()` → treat missing scores as lowest.

`error_chunks(chunks) -> Vec<usize>`: indices (ascending) of chunks containing, case-insensitively, any of the words `error`, `failed`, `failure`, `panic`, `panicked`, `exception`, `traceback`, `fatal` as a whole word (word boundary = not alphanumeric and not `_` on either side).

`render(chunks, selected, total_lines, header) -> String`: the `header` line, then for every selected chunk (ascending) its lines, each as `{line_no}\t{line}`. Omitted ranges are shown as one line `… [lines a-b omitted]` (or `… [line a omitted]` for one line): before the first selected chunk if it does not start at line `chunks[0].start_line`, between non-adjacent selected chunks, and after the last one if it ends before `total_lines`. Lines joined with `\n`, no trailing newline. With nothing selected: header, then `… [lines s-total omitted]`.

## store (`src/store.rs`)

`save(dir, cleaned, raw) -> PathBuf`: create `dir` if needed. Name = first 16 hex chars of SHA-256 of `raw`. Write `cleaned` to `{name}.txt`; if `raw != cleaned`, also write `raw` to `{name}.raw.txt`. Every write goes to a temporary file in `dir` (unique name, e.g. with the process id and a counter) followed by `fs::rename` onto the target, so a reader never sees a partial file and an existing symlink at the target is replaced, not followed. Return the `.txt` path. Calling it again with the same input returns the same path and leaves the same content.

`prune(dir, max_files, keep)`: if `dir` holds more than `max_files` `.txt` files whose name does not end in `.raw.txt`, delete the oldest (by modification time, ties broken by file name) together with their `.raw.txt` siblings until `max_files` remain. The file at path `keep` (if `Some`) is never deleted, even if it is among the oldest. Missing `dir` → `Ok(())`.

## reduce (`src/reduce.rs`)

`reduce(raw, query, source, cfg, scorer) -> Reduced`:

1. `total_tokens = est_tokens(raw)`. If `total_tokens < cfg.threshold_tokens`, or `raw.len()` (bytes) exceeds `cfg.max_input_bytes` → `reduced = false`, `text = raw`, `kept_tokens = total_tokens`, `stored = None`.
2. `Source::Output`: `cleaned = clean(raw, detect(raw), false)`; store with `store::save(cfg.store_dir, cleaned, raw)` then `store::prune(dir, 500, Some(saved_path))`; chunk from line 1. `Source::File { path, start_line }`: `cleaned = clean(raw, Kind::Text, true)`; nothing stored; chunk from `start_line`; the full-text location is `path`.
3. Score. If `scorer.is_lexical()` or there are at most `cfg.rerank_max_docs` chunks, score all chunks with `scorer`. Otherwise score all chunks with `LexicalScorer`, send only the top `cfg.rerank_max_docs` (ties: lower index first) to `scorer`, and give every other chunk the score `lexical_score − 1e6`, so they rank below all candidates. If `scorer` errors, use the lexical scores for all chunks.
4. `always` = for `Source::Output`: the first chunk, then `error_chunks`; for `Source::File`: only `error_chunks` (a file's first chunk is usually a license or imports). `select` with `cfg.budget_tokens`.
5. Header: `[ctxsift: showing ~{kept} of ~{total} tokens,` where `kept` is `est_tokens` of the rendered body (everything after the header line) and `total` is `est_tokens(cleaned)`; the rest of the header is ` chosen for: "{query}". Full text: {path}. Read it with offset/limit or grep for anything not shown.]` where the query is cut to 120 characters (append `…` if cut), and an empty query is written as `(no question)`.
6. `text = render(...)` with `total_lines` = last chunk's `end_line`.
7. Never worse: if there are no chunks, nothing was selected, or `est_tokens(text) >= 0.8 × total_tokens`, return the raw input unreduced (`reduced = false`, `stored` still set if it was stored).

## hook (`src/hook.rs`)

`handle(input, cfg, scorer) -> Option<String>`. `input` is Claude Code's PostToolUse JSON: `tool_name`, `tool_input`, `tool_response`, `transcript_path`, plus other fields. Return `None` (leave output alone) when `CTXSIFT_DISABLE=1`, when the tool is not handled, when a field is missing, or when `reduce` did not reduce. Otherwise return:

```json
{"hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": <tool_response with only the reduced field replaced>}}
```

Cheap first: check the size of the field to reduce against `cfg.threshold_tokens` before reading the transcript; if no handled field is large enough, return `None` without reading it.

`CTXSIFT_LOG`: when it names a file, every handled call appends one JSON line per field whose size was checked — `{"tool", "total_tokens"` (of the original field), `"kept_tokens"` (of the replacement, or the total when it was not reduced), `"reduced"}` — with `Bash` logging `stdout` and, when it was reduced, `stderr` as a second line; logging failures are ignored and never change the hook's result.

Handled tools and their response shapes (captured from Claude Code 2.1.330):

- `Bash`: `tool_response = {stdout, stderr, interrupted, isImage, noOutputExpected}`. Reduce `stdout` with `Source::Output`. Leave `stderr` unchanged unless it alone is above the threshold, then reduce it too. Skip when `isImage` is true. Query = `tool_input.description` + the latest user question (below).
- `Read`: `tool_response = {type: "text", file: {filePath, content, numLines, startLine, totalLines}}`. Reduce `file.content` with `Source::File { path: filePath, start_line: startLine }`, where `startLine` is clamped to at least 1 and at most 1,000,000,000 (missing → 1). Keep the other fields. Query = latest user question. Skip if `type` is not `"text"`.
- `WebFetch`: `tool_response = {bytes, code, codeText, result, durationMs, url}`. Reduce `result` with `Source::Output`. Query = `tool_input.prompt`.

Latest user question: read only the last 256 KiB of the JSONL file at `transcript_path` (seek from the end; drop the first, possibly partial, line when the file is larger than that; missing or unreadable → empty string). Skip lines longer than 1 MiB without parsing them. Take the last line whose JSON has `type == "user"` and whose `message.content` is a string, or an array containing a `{"type":"text","text":...}` block (lines whose content is only `tool_result` blocks are skipped). Use that text, cut to its last 500 characters. Query parts are joined with `" — "`, empty parts dropped.

## main (`src/main.rs`)

- `ctxsift hook`: read stdin, run `hook::handle` with `Config::from_env()` and the scorer (below), print the result if any. Any error: print nothing to stdout, a short message to stderr, exit 0. The hook must never break the agent.
- `ctxsift reduce --query Q [--file PATH] [--budget N] [--threshold N]`: input from `--file` (as `Source::File` with start line 1) or stdin (`Source::Output`); print `Reduced.text`. Exit 2 on bad arguments.
- `ctxsift version`: print the crate version.

Scorer: `RerankClient { url, model, timeout_secs: 20 }` when `cfg.rerank_url` is set, otherwise `LexicalScorer`.
