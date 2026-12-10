#!/usr/bin/env python3
"""Run the Ctxsift benchmark: Claude Code with the hook off and with it on.

For every task in bench/tasks.json and every repetition, the task runs twice
back to back -- once with the hook off, once with the hook on -- so that drift
(model updates, machine load) hits both conditions the same way. Each run
writes its payload to <out>/raw/<task>_<cond>_<rep>.json and its metrics as one
line of <out>/results.jsonl. Summarise with bench/report.py.

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "tasks.json"
DEFAULT_OUT = HERE / "out"

#: The two conditions, in the order they run within one repetition.
CONDITIONS = ("off", "on")
#: The tools whose output the hook reduces (see docs/SPEC.md, "hook").
HOOK_MATCHER = "Bash|Read|WebFetch"
#: A run that takes longer than this is killed and recorded as an error.
RUN_TIMEOUT_SECS = 600
#: How much captured output to keep in a raw file when a run fails.
MAX_CAPTURE_CHARS = 4000
#: The prompt of the warmup run that primes the prompt cache.
WARMUP_PROMPT = "Reply with OK."
#: Warm up again when the cache may have expired (the provider's TTL is 5 min).
WARMUP_AFTER_SECS = 240

#: Field pairs (our name, modelUsage name) summed over every model.
MODEL_FIELDS = (
    ("input_tokens", "inputTokens"),
    ("output_tokens", "outputTokens"),
    ("cache_read_tokens", "cacheReadInputTokens"),
    ("cache_creation_tokens", "cacheCreationInputTokens"),
)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Run the Ctxsift benchmark with Claude Code, hook off versus hook on.",
    )
    parser.add_argument(
        "--tasks",
        default=str(DEFAULT_TASKS),
        help="task list (default: bench/tasks.json)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="output directory (default: bench/out)",
    )
    parser.add_argument(
        "--reps",
        type=positive_int,
        default=2,
        help="repetitions per condition (default: 2)",
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma separated task ids to run instead of all of them",
    )
    parser.add_argument(
        "--binary",
        required=True,
        help="the ctxsift binary the hook runs, for example target/release/ctxsift",
    )
    parser.add_argument(
        "--env",
        default="",
        help="environment prefix for the hook command, "
        "for example CTXSIFT_RERANK_URL=http://127.0.0.1:8090",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=0.5,
        help="--max-budget-usd passed to claude (default: 0.5)",
    )
    return parser.parse_args(argv)


def positive_int(value):
    """argparse type for a whole number of at least 1."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a whole number, got {!r}".format(value))
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected at least 1, got {}".format(parsed))
    return parsed


def load_tasks(path):
    """Read the task list, without checking what is in it."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise SystemExit("cannot read {}: {}".format(path, error))
    try:
        tasks = json.loads(text)
    except json.JSONDecodeError as error:
        raise SystemExit("{} is not valid JSON: {}".format(path, error))
    if not isinstance(tasks, list):
        raise SystemExit("{} must hold a list of tasks".format(path))
    return tasks


def filter_tasks(tasks, only):
    """Keep the tasks named in `only`, in the order they are named."""
    wanted = [item.strip() for item in only.split(",") if item.strip()]
    if not wanted:
        return tasks

    by_id = {}
    for task in tasks:
        if isinstance(task, dict) and isinstance(task.get("id"), str):
            by_id.setdefault(task["id"], task)
    unknown = [item for item in wanted if item not in by_id]
    if unknown:
        raise SystemExit("unknown task id(s): {}".format(", ".join(unknown)))

    selected = []
    for item in wanted:
        if item not in selected:
            selected.append(item)
    return [by_id[item] for item in selected]


def validate_tasks(tasks, path):
    """Reject a task list that cannot produce a meaningful measurement."""
    if not tasks:
        raise SystemExit("{} holds no tasks".format(path))

    seen = set()
    problems = []
    for index, task in enumerate(tasks, 1):
        if not isinstance(task, dict):
            problems.append("task {} is not an object".format(index))
            continue

        task_id = task.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            problems.append("task {} has no id".format(index))
            continue
        if task_id in seen:
            problems.append("duplicate task id {}".format(task_id))
        seen.add(task_id)

        prompt = task.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            problems.append("{} has no prompt".format(task_id))

        cwd = task.get("cwd")
        if not isinstance(cwd, str) or not cwd.strip():
            problems.append("{} has no cwd".format(task_id))
        elif not os.path.isabs(os.path.expanduser(cwd)):
            problems.append("{} has a relative cwd, it must be absolute: {}".format(task_id, cwd))
        elif not os.path.isdir(os.path.expanduser(cwd)):
            problems.append("{} has a cwd that is not a directory: {}".format(task_id, cwd))

        for key in ("allowed_tools", "expect"):
            value = task.get(key)
            if value is None:
                continue
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                problems.append("{} has a {} that is not a list of strings".format(task_id, key))

    if problems:
        raise SystemExit("bad tasks in {}:\n  {}".format(path, "\n  ".join(problems)))


def resolve_binary(value):
    """The absolute path of the ctxsift binary the hook will run."""
    path = Path(os.path.expanduser(value))
    if path.is_file():
        return str(path.resolve())
    found = shutil.which(value)
    if found:
        return os.path.abspath(found)
    raise SystemExit(
        "the ctxsift binary was not found: {}\n"
        "build it with `cargo build --release` and pass "
        "--binary target/release/ctxsift".format(value)
    )


def hook_command(binary, env_prefix, log_path=None):
    """The shell command Claude Code runs as the PostToolUse hook."""
    parts = []
    prefix = env_prefix.strip()
    if prefix:
        parts.append(prefix)
    if log_path is not None:
        parts.append("CTXSIFT_LOG=" + shlex.quote(str(log_path)))
    parts.append(shlex.quote(binary))
    parts.append("hook")
    return " ".join(parts)


def build_settings(condition, binary=None, env_prefix="", log_path=None):
    """The settings file for one run; the hook log path is per run."""
    if condition == "off":
        return {"hooks": {}}
    return {
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": HOOK_MATCHER,
                    "hooks": [
                        {"type": "command", "command": hook_command(binary, env_prefix, log_path)}
                    ],
                }
            ]
        }
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_command(prompt, settings_path, allowed_tools, max_budget_usd):
    """The argument vector for one headless Claude Code run."""
    command = ["claude", "-p", prompt, "--model", "haiku", "--settings", str(settings_path)]
    if allowed_tools:
        command.append("--allowedTools")
        command.extend(allowed_tools)
    command.extend(["--output-format", "json", "--max-budget-usd", "{:g}".format(max_budget_usd)])
    return command


def parse_output(stdout):
    """The JSON object Claude Code printed, or None when there is none."""
    if not stdout:
        return None
    stripped = stdout.strip()
    if not stripped:
        return None

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        return payload

    # A warning or a progress line may precede the payload, so try the lines
    # from the end: the last object on stdout is the one we want.
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def number(value):
    """`value` as int or float, or None when it is not a number."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def integer(value):
    """`value` as an int, or None when it is not a number."""
    parsed = number(value)
    return None if parsed is None else int(parsed)


def sum_models(model_usage):
    """Sum tokens and cost over every model of `modelUsage`.

    Returns (per model sums, totals); totals is None when the field is absent,
    so that a run without usage data stays visible instead of looking free.
    """
    models = {}
    if not isinstance(model_usage, dict) or not model_usage:
        return models, None

    totals = dict((name, 0) for name, _ in MODEL_FIELDS)
    totals["cost_usd"] = 0.0
    for name, entry in model_usage.items():
        if not isinstance(entry, dict):
            continue
        summed = {}
        for ours, theirs in MODEL_FIELDS:
            value = integer(entry.get(theirs))
            summed[ours] = 0 if value is None else value
        cost = number(entry.get("costUSD"))
        summed["cost_usd"] = 0.0 if cost is None else float(cost)
        models[str(name)] = summed
        for ours, _ in MODEL_FIELDS:
            totals[ours] += summed[ours]
        totals["cost_usd"] += summed["cost_usd"]
    return models, totals


def pick(totals, key):
    return None if totals is None else totals[key]


def metrics_from_payload(payload):
    """The metric fields of one run, taken from the JSON Claude Code printed."""
    models, totals = sum_models(payload.get("modelUsage"))
    result = payload.get("result")
    usage = payload.get("usage")
    return {
        "result": result if isinstance(result, str) else "",
        "num_turns": integer(payload.get("num_turns")),
        "total_cost_usd": number(payload.get("total_cost_usd")),
        "duration_ms": integer(payload.get("duration_ms")),
        "usage": usage if isinstance(usage, dict) else None,
        "models": models,
        "input_tokens": pick(totals, "input_tokens"),
        "output_tokens": pick(totals, "output_tokens"),
        "cache_read_tokens": pick(totals, "cache_read_tokens"),
        "cache_creation_tokens": pick(totals, "cache_creation_tokens"),
        "model_cost_usd": pick(totals, "cost_usd"),
    }


def judge(result, expect):
    """(correct, missing): every expected string appears in the result."""
    haystack = (result or "").casefold()
    missing = [item for item in expect if item.casefold() not in haystack]
    return not missing, missing


def safe_name(task_id):
    """A file name safe version of a task id."""
    cleaned = "".join(
        char if (char.isalnum() or char in "-_.") else "_" for char in str(task_id)
    )
    return cleaned or "task"


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def capture(value):
    """A readable, bounded tail of captured output."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    text = str(value)
    if len(text) > MAX_CAPTURE_CHARS:
        return "..." + text[-MAX_CAPTURE_CHARS:]
    return text


def write_raw(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def child_environment():
    """The environment for claude; CTXSIFT_DISABLE would void the experiment."""
    environment = os.environ.copy()
    if environment.pop("CTXSIFT_DISABLE", None) is not None:
        print(
            "warning: CTXSIFT_DISABLE was set in this shell; dropping it, "
            "it would disable the hook in the 'on' condition",
            file=sys.stderr,
        )
    return environment


def finish_failed(row, raw_path, started, message, exit_code, stdout, stderr):
    """Record a run that produced no usable JSON."""
    row["exit_code"] = exit_code
    row["wall_ms"] = round((time.monotonic() - started) * 1000)
    row["ok"] = False
    row["error"] = message
    row["correct"] = False
    row["missing"] = list(row.get("expect") or [])
    write_raw(
        raw_path,
        {
            "error": message,
            "task": row["task"],
            "condition": row["condition"],
            "rep": row["rep"],
            "exit_code": exit_code,
            "command": row["command"],
            "stdout_tail": capture(stdout),
            "stderr_tail": capture(stderr),
        },
    )
    return row


def condition_order(rep):
    """Which condition runs first: off leads odd reps, on leads even ones."""
    return CONDITIONS if rep % 2 == 1 else tuple(reversed(CONDITIONS))


def reset_log(path):
    """Drop a log left by an earlier run, so the counts are this run's only."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        print("warning: cannot clear {}: {}".format(path, error), file=sys.stderr)


def read_hooklog(path):
    """(hook_calls, hook_reduced, hook_saved_tokens) from the hook's log."""
    calls = 0
    reduced = 0
    saved = 0
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        return 0, 0, 0

    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            calls += 1
            if entry.get("reduced") is not True:
                continue
            reduced += 1
            total = number(entry.get("total_tokens"))
            kept = number(entry.get("kept_tokens"))
            if total is not None and kept is not None:
                saved += int(total) - int(kept)
    return calls, reduced, saved


def run_warmup(task_cwd, ctx):
    """One run with no tools and no hook, to put the shared prompt in the cache."""
    settings_path = ctx["settings_dir"] / "warmup.json"
    write_json(settings_path, build_settings("off"))
    command = build_command(WARMUP_PROMPT, settings_path, [], ctx["max_budget_usd"])
    try:
        subprocess.run(
            command,
            cwd=task_cwd,
            env=ctx["environment"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=RUN_TIMEOUT_SECS,
            encoding="utf-8",
            errors="replace",
        )
    except (subprocess.TimeoutExpired, OSError) as error:
        print("warning: warmup failed: {}".format(error), file=sys.stderr)


def maybe_warmup(task_cwd, ctx, state):
    """Warm up when the cache may have expired; True when it ran."""
    last = state.get("finished")
    if last is not None and (time.monotonic() - last) <= WARMUP_AFTER_SECS:
        return False
    run_warmup(task_cwd, ctx)
    state["finished"] = time.monotonic()
    return True


def run_one(task, condition, rep, ctx):
    """Run one condition of one repetition of one task and return its row."""
    task_id = task["id"]
    allowed_tools = [str(tool) for tool in (task.get("allowed_tools") or [])]
    expect = [str(item) for item in (task.get("expect") or [])]
    name = "{}_{}_{}".format(safe_name(task_id), condition, rep)
    raw_path = ctx["raw_dir"] / (name + ".json")
    log_path = ctx["hooklog_dir"] / (name + ".jsonl")

    # One settings file per run: the hook log path belongs to a single run.
    if condition == "on":
        reset_log(log_path)
        settings = build_settings(condition, ctx["binary"], ctx["env_prefix"], log_path)
    else:
        settings = build_settings(condition)
    settings_path = ctx["settings_dir"] / (name + ".json")
    write_json(settings_path, settings)
    command = build_command(task["prompt"], settings_path, allowed_tools, ctx["max_budget_usd"])

    row = {
        "task": task_id,
        "condition": condition,
        "rep": rep,
        "started_at": utc_now(),
        "command": command,
        "expect": expect,
    }

    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=task["cwd"],
            env=ctx["environment"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=RUN_TIMEOUT_SECS,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as expired:
        return finish_failed(
            row,
            raw_path,
            started,
            "timeout after {}s".format(RUN_TIMEOUT_SECS),
            None,
            expired.stdout,
            expired.stderr,
        )
    except OSError as error:
        return finish_failed(
            row, raw_path, started, "cannot run claude: {}".format(error), None, "", ""
        )

    payload = parse_output(completed.stdout)
    if payload is None:
        return finish_failed(
            row,
            raw_path,
            started,
            "no JSON in stdout (claude exited {})".format(completed.returncode),
            completed.returncode,
            completed.stdout,
            completed.stderr,
        )

    row.update(metrics_from_payload(payload))
    row["exit_code"] = completed.returncode
    row["wall_ms"] = round((time.monotonic() - started) * 1000)
    correct, missing = judge(row["result"], expect)
    row["correct"] = correct
    row["missing"] = missing
    row["ok"] = True
    if completed.returncode != 0:
        row["ok"] = False
        row["error"] = "claude exited with {}".format(completed.returncode)
    elif payload.get("is_error"):
        row["ok"] = False
        row["error"] = "claude reported an error ({})".format(
            payload.get("subtype") or "is_error"
        )
    if not row["ok"]:
        row["correct"] = False
    if condition == "on":
        calls, reduced, saved = read_hooklog(log_path)
        row["hook_calls"] = calls
        row["hook_reduced"] = reduced
        row["hook_saved_tokens"] = saved
    else:
        row["hook_calls"] = 0
        row["hook_reduced"] = 0
        row["hook_saved_tokens"] = 0
    write_raw(raw_path, payload)
    return row


def crash_row(task, condition, rep, error):
    """A row for a run the runner itself failed to make."""
    return {
        "task": task["id"],
        "condition": condition,
        "rep": rep,
        "started_at": utc_now(),
        "ok": False,
        "error": "runner error: {}".format(error),
        "correct": False,
        "total_cost_usd": None,
        "num_turns": None,
        "duration_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "cache_read_tokens": None,
        "cache_creation_tokens": None,
    }


def append_row(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    args = parse_args(argv)
    tasks_path = Path(args.tasks).expanduser()

    tasks = load_tasks(tasks_path)
    tasks = filter_tasks(tasks, args.only)
    validate_tasks(tasks, tasks_path)
    for task in tasks:
        task["cwd"] = os.path.expanduser(task["cwd"])

    out_dir = Path(args.out).expanduser().resolve()
    raw_dir = out_dir / "raw"
    settings_dir = out_dir / "settings"
    hooklog_dir = out_dir / "hooklog"
    for directory in (raw_dir, settings_dir, hooklog_dir):
        directory.mkdir(parents=True, exist_ok=True)

    binary = resolve_binary(args.binary)

    results_path = out_dir / "results.jsonl"
    if results_path.exists() and results_path.stat().st_size > 0:
        backup = results_path.with_name("results.jsonl.bak")
        os.replace(str(results_path), str(backup))
        print("previous results moved to {}".format(backup), file=sys.stderr)

    ctx = {
        "raw_dir": raw_dir,
        "settings_dir": settings_dir,
        "hooklog_dir": hooklog_dir,
        "binary": binary,
        "env_prefix": args.env,
        "max_budget_usd": args.max_budget_usd,
        "environment": child_environment(),
    }

    total = len(tasks) * len(CONDITIONS) * args.reps
    print(
        "{} task(s), {} rep(s), {} measured run(s) plus warmups".format(
            len(tasks), args.reps, total
        ),
        file=sys.stderr,
    )
    print(
        "budget ${:g} per run, timeout {}s, warmup when idle for more than {}s".format(
            args.max_budget_usd, RUN_TIMEOUT_SECS, WARMUP_AFTER_SECS
        ),
        file=sys.stderr,
    )
    print(
        "hook command: {}".format(
            hook_command(binary, args.env, hooklog_dir / "<task>_on_<rep>.jsonl")
        ),
        file=sys.stderr,
    )
    print("results: {}".format(results_path), file=sys.stderr)

    done = 0
    failures = 0
    state = {"finished": None}
    for task in tasks:
        for rep in range(1, args.reps + 1):
            for condition in condition_order(rep):
                if maybe_warmup(task["cwd"], ctx, state):
                    print(
                        "[{}/{}] {}: warmup before {} rep{}".format(
                            done + 1, total, task["id"], condition, rep
                        ),
                        file=sys.stderr,
                    )
                done += 1
                try:
                    row = run_one(task, condition, rep, ctx)
                except Exception as error:  # one broken run must not end the bench
                    row = crash_row(task, condition, rep, error)
                state["finished"] = time.monotonic()
                append_row(results_path, row)

                if row.get("ok"):
                    status = "ok  cost ${:.4f}  turns {}  correct {}".format(
                        row.get("total_cost_usd") or 0.0,
                        row.get("num_turns") if row.get("num_turns") is not None else "?",
                        "yes" if row.get("correct") else "no",
                    )
                else:
                    failures += 1
                    status = "ERROR {}".format(row.get("error") or "failed")
                print(
                    "[{}/{}] {} {} rep{}: {}".format(
                        done, total, task["id"], condition, rep, status
                    ),
                    file=sys.stderr,
                )

    print("", file=sys.stderr)
    print("{} run(s), {} failed".format(done, failures), file=sys.stderr)
    print("raw runs: {}".format(raw_dir), file=sys.stderr)
    print("summarise with bench/report.py", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
