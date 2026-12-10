# First token benchmark (2026-12-11)

Claude Code 2.1.330, model Haiku, 8 tasks on real data, Ctxsift off vs on, 2 runs each (32 runs), warmup run before measuring, condition order alternated per rep. Reranker: Qwen3-Reranker-0.6B Q8 via llama-server, BM25 prefilter to 48 chunks. Raw rows: [results/2026-12-11-haiku.jsonl](results/2026-12-11-haiku.jsonl).

Tasks: three questions about large real source files (tokio, ureq, html2text), three about real command output (`man curl`, `man rsync`, `cargo metadata`), two about real web pages (Cargo profiles docs, Claude Code hooks docs). Every answer was checked beforehand. All 32 runs answered correctly.

| | off | on | change |
|---|--:|--:|--:|
| Total cost, all tasks | $0.127 | $0.150 | +18% |
| Excluding `web-claude-hooks` | $0.084 | $0.081 | −3% |
| Only tasks where the hook reduced something | $0.037 | $0.035 | −5% |
| `web-cargo-profiles` | $0.0079/run | $0.0065/run | −17%, 3.5 → 2.5 turns |
| `web-claude-hooks` | $0.0218/run | $0.0345/run | +58% |

## What we learned

1. **The hook rarely fires.** In 5 of 8 tasks it reduced nothing. The agent filtered on its own: `grep` before `Read`, `man curl | grep`, small `offset/limit` reads. Outputs that reached the model were mostly under the 3,000-token threshold.
2. **The fixed prompt dominates.** Every run carries a ~46K-token system prompt (skills, MCP instructions, CLAUDE.md) that is read from cache each turn. A tool output of a few thousand tokens is small next to it, so even a good reduction moves the bill by a few percent.
3. **A partial view can cost more than it saves.** In `web-claude-hooks` the answer sits at character ~90K of a 305K page, beyond WebFetch's first window. The agent delegated to a web-fetch subagent; with Ctxsift on, the main agent saw "partial view", distrusted it and sent the subagent back for more (up to 10 fetches, output tokens ×3).
4. **Where it helps:** a single large page where the answer is in the window (`web-cargo-profiles`): fewer turns, −17%.

## Next

- Do not reduce when the agent is paging (WebFetch with `offset`, Read with `offset`); reduce only first, unfiltered reads.
- Make the header less alarming while staying honest, and test whether it changes the agent's verification behaviour.
- Measure on long real sessions (many tool calls, growing context) rather than single questions; the savings model predicts gains grow with remaining turns.
- Repeat with more runs per task; two runs are not enough to separate a few percent from noise.
