# Ctxsift

A local input reducer for coding agents. Ctxsift sits between an agent's tools and the frontier model and passes on only the parts of large tool outputs (shell output, file reads, web pages) that matter for the current question.

**Status:** v0.1 skeleton. The pipeline, the Claude Code hook and the CLI work and are tested (181 tests); token savings are not measured yet.

## Idea

- **One job:** reduce input. Ctxsift does not write code or summarize.
- **Verbatim, not rewritten:** rule-based cleanup, then chunking, then a small local reranker scores each chunk against the question. Selected chunks are returned unchanged, with line numbers. No generated text, so nothing is made up.
- **Raw data stays reachable:** the full output is written to disk and its path is included in the reduced output.
- **Cache-safe:** output is reduced once, before it enters the conversation. Earlier messages and tool definitions are never changed, so the provider's prompt cache keeps working.
- **Only where it pays:** small outputs pass through untouched.

## Planned integration

1. Claude Code `PostToolUse` hook (`updatedToolOutput`) for large Bash, Read and WebFetch results.
2. MCP tools for question-driven reads, usable from other agents too.

The reranker runs as a separate local server (llama.cpp `/v1/rerank`). Candidates: Qwen3-Reranker-0.6B, jina-reranker-v3.5.

## Usage

Build: `cargo build --release`.

Optional reranker (without it Ctxsift uses BM25):

```bash
llama-server -m qwen3-reranker-0.6b-q8_0.gguf --reranking --port 8090 -c 32768 -ub 8192 -b 8192
export CTXSIFT_RERANK_URL=http://127.0.0.1:8090
```

Claude Code hook (`settings.json`):

```json
{"hooks": {"PostToolUse": [{"matcher": "Bash|Read|WebFetch",
  "hooks": [{"type": "command", "command": "/path/to/ctxsift hook"}]}]}}
```

CLI: `some-command | ctxsift reduce --query "what am I looking for"`.

Settings (env): `CTXSIFT_THRESHOLD` (3000 tokens), `CTXSIFT_BUDGET` (1500), `CTXSIFT_CHUNK` (200), `CTXSIFT_RERANK_MAX_DOCS` (48), `CTXSIFT_MAX_INPUT_BYTES` (8 MiB), `CTXSIFT_STORE_DIR` (`~/.cache/ctxsift/raw`), `CTXSIFT_DISABLE=1`. Spec: [docs/SPEC.md](docs/SPEC.md).

First numbers on an Apple Silicon Mac with Qwen3-Reranker-0.6B Q8: scoring ~40K tokens (195 chunks) takes ~15 s; with the BM25 prefilter (top 48 to the model) the whole reduction takes ~2.8 s.

## Measuring

Savings are measured from real billed usage (`input`, `cache_creation`, `cache_read`, `output` tokens in agent transcripts), with the same tasks run with Ctxsift on and off, plus how often the agent had to go back to the raw output. No bytes/4 estimates.

## License

MIT
