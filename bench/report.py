#!/usr/bin/env python3
"""Summarise bench/out/results.jsonl as markdown tables, off versus on.

One table per task and one for the totals: mean cost, mean input side tokens
split into input, cache creation and cache read, mean output tokens, mean turns,
how many runs answered correctly, and for the hook condition how often and how
much it reduced. A row with a missing core field counts as zero and marks the
run as an error.

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "out" / "results.jsonl"

CONDITIONS = ("off", "on")
HEADER = (
    "condition",
    "runs",
    "errors",
    "mean cost",
    "mean input side",
    "mean input",
    "mean cache creation",
    "mean cache read",
    "mean output",
    "mean turns",
    "correct",
    "hook reduced",
    "hook saved tokens",
)
BLANK = "-"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="report.py",
        description="Print markdown tables for the results of bench/run.py.",
    )
    parser.add_argument(
        "results",
        nargs="?",
        default=str(DEFAULT_RESULTS),
        help="path to results.jsonl (default: bench/out/results.jsonl)",
    )
    return parser.parse_args(argv)


def load_rows(path):
    """Every JSON object in the file, skipping lines that are not one."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                print("{}:{}: skipped, not JSON ({})".format(path, number, error), file=sys.stderr)
                continue
            if not isinstance(row, dict):
                print("{}:{}: skipped, not an object".format(path, number), file=sys.stderr)
                continue
            if row.get("condition") not in CONDITIONS:
                print(
                    "{}:{}: unexpected condition {!r}".format(path, number, row.get("condition")),
                    file=sys.stderr,
                )
            rows.append(row)
    return rows


def dedupe(rows):
    """Keep the last row of every (task, condition, rep); report how many went."""
    kept = {}
    order = []
    dropped = 0
    for index, row in enumerate(rows):
        rep = row.get("rep")
        if isinstance(rep, bool) or not isinstance(rep, (int, float, str)):
            # No usable repetition number: keep the row as its own entry.
            rep = "line-{}".format(index)
        key = (str(row.get("task") or "?"), str(row.get("condition") or "?"), rep)
        if key in kept:
            dropped += 1
        else:
            order.append(key)
        kept[key] = row
    return [kept[key] for key in order], dropped


def num(value):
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


def read_run(row):
    """One run with numbers filled in; missing core fields become 0 and a problem."""
    problems = []
    if row.get("error"):
        problems.append(str(row.get("error")))
    if row.get("ok") is False:
        problems.append("run not ok")

    def take(key):
        value = num(row.get(key))
        if value is None:
            problems.append("missing " + key)
            return 0.0
        return float(value)

    cost = take("total_cost_usd")
    input_tokens = take("input_tokens")
    cache_creation = take("cache_creation_tokens")
    cache_read = take("cache_read_tokens")
    output_tokens = take("output_tokens")
    turns = take("num_turns")

    # The hook counters are instrumentation, not usage: absent means 0, not an
    # error, so that a results file written before they existed still reports.
    hook_reduced = num(row.get("hook_reduced")) or 0.0
    hook_saved = num(row.get("hook_saved_tokens")) or 0.0

    correct = row.get("correct")
    if not isinstance(correct, bool):
        expect = row.get("expect")
        result = row.get("result")
        if isinstance(result, str) and isinstance(expect, list):
            haystack = result.casefold()
            correct = all(str(item).casefold() in haystack for item in expect)
        else:
            correct = False
            problems.append("missing correct")

    return {
        "task": str(row.get("task") or "?"),
        "condition": str(row.get("condition") or "?"),
        "cost": cost,
        "input": input_tokens,
        "cache_creation": cache_creation,
        "cache_read": cache_read,
        "input_side": input_tokens + cache_creation + cache_read,
        "output": output_tokens,
        "turns": turns,
        "hook_reduced": float(hook_reduced),
        "hook_saved": float(hook_saved),
        "correct": bool(correct),
        "problems": problems,
    }


def summarise(runs):
    """Means over the runs of one condition, or None when there are none."""
    count = len(runs)
    if not count:
        return None
    return {
        "runs": count,
        "errors": sum(1 for run in runs if run["problems"]),
        "cost": sum(run["cost"] for run in runs) / count,
        "input_side": sum(run["input_side"] for run in runs) / count,
        "input": sum(run["input"] for run in runs) / count,
        "cache_creation": sum(run["cache_creation"] for run in runs) / count,
        "cache_read": sum(run["cache_read"] for run in runs) / count,
        "output": sum(run["output"] for run in runs) / count,
        "turns": sum(run["turns"] for run in runs) / count,
        "hook_reduced": sum(run["hook_reduced"] for run in runs) / count,
        "hook_saved": sum(run["hook_saved"] for run in runs) / count,
        "correct": sum(1 for run in runs if run["correct"]),
    }


def percent_change(before, after):
    if not before:
        return "n/a"
    return "{:+.1f}%".format((after - before) / before * 100.0)


def cells(summary, condition):
    """The value cells of one condition row, in HEADER order."""
    if summary is None:
        return [BLANK] * (len(HEADER) - 1)
    if condition == "on":
        hooks = [
            "{:.1f}".format(summary["hook_reduced"]),
            "{:,.0f}".format(summary["hook_saved"]),
        ]
    else:
        hooks = [BLANK, BLANK]
    return [
        str(summary["runs"]),
        str(summary["errors"]),
        "${:.4f}".format(summary["cost"]),
        "{:,.0f}".format(summary["input_side"]),
        "{:,.0f}".format(summary["input"]),
        "{:,.0f}".format(summary["cache_creation"]),
        "{:,.0f}".format(summary["cache_read"]),
        "{:,.0f}".format(summary["output"]),
        "{:.1f}".format(summary["turns"]),
        "{}/{}".format(summary["correct"], summary["runs"]),
    ] + hooks


def change_cells(off, on):
    """Percent change of every cost and token column, `on` against `off`."""
    if not (off and on):
        return ["", "", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "", "", "", ""]
    return [
        "",
        "",
        percent_change(off["cost"], on["cost"]),
        percent_change(off["input_side"], on["input_side"]),
        percent_change(off["input"], on["input"]),
        percent_change(off["cache_creation"], on["cache_creation"]),
        percent_change(off["cache_read"], on["cache_read"]),
        percent_change(off["output"], on["output"]),
        "",
        "",
        "",
        "",
    ]


def table(off, on):
    """A markdown table for one task or for the totals."""
    lines = [
        "| " + " | ".join(HEADER) + " |",
        "| " + " | ".join(["---"] + ["--:"] * (len(HEADER) - 1)) + " |",
        "| " + " | ".join([CONDITIONS[0]] + cells(off, CONDITIONS[0])) + " |",
        "| " + " | ".join([CONDITIONS[1]] + cells(on, CONDITIONS[1])) + " |",
        "| " + " | ".join(["on vs off"] + change_cells(off, on)) + " |",
    ]
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    path = Path(args.results).expanduser()
    if not path.is_file():
        print("no results file at {}; run bench/run.py first".format(path), file=sys.stderr)
        return 2

    rows, dropped = dedupe(load_rows(path))
    if dropped:
        print("ignored {} duplicate row(s)".format(dropped), file=sys.stderr)
    if not rows:
        print("{} holds no results".format(path), file=sys.stderr)
        return 1

    runs = [read_run(row) for row in rows]

    order = []
    grouped = {}
    for run in runs:
        task = run["task"]
        if task not in grouped:
            grouped[task] = {condition: [] for condition in CONDITIONS}
            order.append(task)
        grouped[task].setdefault(run["condition"], []).append(run)

    print("# Ctxsift benchmark")
    print()
    print("Results: `{}`".format(path))
    print()
    for task in order:
        off = summarise(grouped[task].get(CONDITIONS[0], []))
        on = summarise(grouped[task].get(CONDITIONS[1], []))
        print("## {}".format(task))
        print()
        print(table(off, on))
        print()

    totals = {
        name: summarise([run for run in runs if run["condition"] == name]) for name in CONDITIONS
    }
    print("## Totals")
    print()
    print(table(totals[CONDITIONS[0]], totals[CONDITIONS[1]]))
    print()
    print("Input side is input + cache creation + cache read. Means are per run; the")
    print("hook columns are only measured in the `on` condition. Change is `on` against")
    print("`off`, and n/a where `off` is zero.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
