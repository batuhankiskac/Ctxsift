# Ctxsift

A local input reducer for coding agents. Ctxsift sits between an agent's tools and the frontier model and passes on only the parts of large tool outputs (shell output, file reads, web pages) that matter for the current question.

**Status:** early design. Nothing works yet.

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

## Measuring

Savings are measured from real billed usage (`input`, `cache_creation`, `cache_read`, `output` tokens in agent transcripts), with the same tasks run with Ctxsift on and off, plus how often the agent had to go back to the raw output. No bytes/4 estimates.

## License

MIT
