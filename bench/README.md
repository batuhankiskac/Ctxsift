# Benchmark

Measures what the Ctxsift hook saves on real coding-agent tasks: every task runs
once with the hook off and once with it on, and billed token usage is compared.
Nothing is estimated; the numbers come from Claude Code's own
`--output-format json` payload.

## Prepare

```bash
cargo build --release
```

`bench/tasks.json` is a list of tasks:

| field | meaning |
| --- | --- |
| `id` | unique name, used in file names |
| `prompt` | what the agent is asked |
| `cwd` | absolute directory to run in |
| `allowed_tools` | tool names passed to `--allowedTools` |
| `expect` | strings that must all appear in the final result, case-insensitive |

## Run

```bash
python3 bench/run.py \
  --binary target/release/ctxsift \
  --env CTXSIFT_RERANK_URL=http://127.0.0.1:8090
```

Each measured run is `claude -p <prompt> --model haiku --settings <file>
--allowedTools ... --output-format json --max-budget-usd <budget>` in the task's
`cwd`, with a 600 s timeout.

Two things keep the comparison honest:

- **Warmup.** Before a measured run, and only when more than 240 s have passed
  since the previous run finished (the provider caches prompts for 5 min), one
  unrecorded run of `Reply with OK.` with no tools and the hook off primes the
  cache. Without it the ~46K token system prompt makes whichever run goes first
  pay for cache creation.
- **Alternation.** Within a task the order flips per repetition: rep 1 runs off
  then on, rep 2 runs on then off, and so on, so a drift in the model or the
  machine lands on both conditions.

| flag | default | meaning |
| --- | --- | --- |
| `--tasks` | `bench/tasks.json` | task list |
| `--out` | `bench/out` | output directory |
| `--reps` | `2` | repetitions per condition |
| `--only` | all | comma separated task ids |
| `--binary` | required | the binary the hook runs |
| `--env` | none | environment prefix for the hook command, passed verbatim |
| `--max-budget-usd` | `0.5` | passed to claude |

Every run gets its own settings file, because the hook log belongs to one run:
`on` is `<env prefix> CTXSIFT_LOG=<out>/hooklog/<task>_on_<rep>.jsonl <binary>
hook` on `PostToolUse` for `Bash|Read|WebFetch`, `off` is `{"hooks": {}}`. Those
files are the only difference between the conditions, so make sure your own
`.claude/settings.json` does not already register the hook.

## Output

```
bench/out/
  settings/    one settings file per run, plus warmup.json
  hooklog/<task>_on_<rep>.jsonl   written by the hook when CTXSIFT_LOG is set
  raw/<task>_<cond>_<rep>.json
  results.jsonl                   one row per run
```

`results.jsonl` rows carry `task`, `condition`, `rep`, `ok`, `error`, `result`,
`correct`, `num_turns`, `total_cost_usd`, `duration_ms`, `usage` as printed by
Claude Code, the token sums over all models of `modelUsage` (`input_tokens`,
`output_tokens`, `cache_read_tokens`, `cache_creation_tokens`, `model_cost_usd`),
the per model breakdown in `models`, and for `on` runs three counters read back
from the hook log: `hook_calls`, `hook_reduced` (lines with `reduced` true) and
`hook_saved_tokens` (sum of `total_tokens - kept_tokens` over those lines). A run
that timed out or printed no JSON is stored as an error row and its raw file
holds the captured output instead. Warmups are never recorded.

Rerunning moves the old `results.jsonl` to `results.jsonl.bak`.

## Report

```bash
python3 bench/report.py            # bench/out/results.jsonl
python3 bench/report.py path/to/results.jsonl
```

Prints markdown: one table per task and a totals table with, per condition, mean
cost, mean input side tokens (`input + cache creation + cache read`) and its
three parts separately, mean output tokens, mean turns and the correct count;
the `on` rows also show the mean hook reductions and saved tokens. The last row
gives the percent change of every cost and token column, `on` against `off`.
Missing fields count as 0 and mark the run as an error.
