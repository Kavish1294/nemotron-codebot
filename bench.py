#!/usr/bin/env python3
"""Measure the code bot on a fixed task suite: task success rate and time per turn.

Each task in bench/tasks/<name>/ is a small project (repo/), a request
(task.json) and a hidden check (check.py). For every task the bench copies the
project to a temp folder, sends the request as one user turn, approves every
edit and command the model proposes, then runs check.py in that folder. The
check passes when it exits 0; it can read the bot's final reply from the file
named by BENCH_REPLY_FILE.

Usage:
  export VLLM_URL=http://<gpu-host>:8000/v1
  python bench.py                          # all tasks once
  python bench.py --repeat 3 --out results.json
  python bench.py fix-median add-cli-flag  # just these tasks
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import llm
from agent import Agent
from tools import Toolbox

TASKS_DIR = Path(__file__).resolve().parent / "bench" / "tasks"
CHECK_TIMEOUT = 60


def run_check(task_dir, work, reply):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(reply)
    try:
        out = subprocess.run([sys.executable, str(task_dir / "check.py")], cwd=work,
                             env={**os.environ, "BENCH_REPLY_FILE": f.name},
                             capture_output=True, text=True, timeout=CHECK_TIMEOUT)
        return out.returncode == 0, (out.stdout + out.stderr).strip()[-500:]
    except subprocess.TimeoutExpired:
        return False, f"check timed out after {CHECK_TIMEOUT}s"
    finally:
        os.unlink(f.name)


def run_task(task_dir, complete, budget):
    spec = json.loads((task_dir / "task.json").read_text())
    stats = {"model_calls": 0, "model_seconds": 0.0}

    def timed_complete(messages, tools):
        t = time.perf_counter()
        try:
            return complete(messages, tools)
        finally:
            stats["model_calls"] += 1
            stats["model_seconds"] += time.perf_counter() - t

    tool_calls = approvals = 0

    def on_event(kind, data):
        nonlocal tool_calls
        tool_calls += kind == "tool_call"

    result = {"task": task_dir.name}
    with tempfile.TemporaryDirectory(prefix=f"bench-{task_dir.name}-") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(task_dir / "repo", work)
        agent = Agent(timed_complete, Toolbox(work), budget, on_event)
        reply, error = "", None
        start = time.perf_counter()
        try:
            event = agent.send(spec["prompt"])
            while event["status"] == "needs_approval":
                approvals += 1
                event = agent.resolve(True)
            reply = event["reply"]
            error = event.get("note")
        except Exception as e:  # model server down, bad response, ...
            error = f"{type(e).__name__}: {e}"
        result["turn_seconds"] = round(time.perf_counter() - start, 3)
        passed, check_output = run_check(task_dir, work, reply)
    result.update(passed=passed, model_calls=stats["model_calls"],
                  model_seconds=round(stats["model_seconds"], 3),
                  tool_calls=tool_calls, approvals=approvals)
    if error:
        result["error"] = error
    if not passed:
        result["check_output"] = check_output
    return result


def summarize(runs):
    turns = [r["turn_seconds"] for r in runs]
    calls = sum(r["model_calls"] for r in runs)
    return {
        "tasks_run": len(runs),
        "passed": sum(r["passed"] for r in runs),
        "success_rate": round(sum(r["passed"] for r in runs) / len(runs), 3),
        "turn_seconds_mean": round(statistics.mean(turns), 3),
        "turn_seconds_median": round(statistics.median(turns), 3),
        "turn_seconds_max": round(max(turns), 3),
        "model_calls_per_turn": round(calls / len(runs), 2),
        "seconds_per_model_call": round(sum(r["model_seconds"] for r in runs) / calls, 3) if calls else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", nargs="*", help="task names (default: all in bench/tasks)")
    parser.add_argument("--repeat", type=int, default=1, help="run each task this many times")
    parser.add_argument("--out", help="write the full results as JSON to this file")
    args = parser.parse_args()

    names = args.tasks or sorted(p.name for p in TASKS_DIR.iterdir() if (p / "task.json").exists())
    missing = [n for n in names if not (TASKS_DIR / n / "task.json").exists()]
    if missing:
        sys.exit(f"unknown task(s): {', '.join(missing)}")
    budget = int(os.environ.get("CONTEXT_BUDGET", "24000"))
    try:
        model = llm.resolve_model()
    except Exception as e:
        sys.exit(f"Could not reach vLLM at {llm.BASE_URL}: {e}")
    print(f"Benchmarking {model} @ {llm.BASE_URL}: {len(names)} task(s) x {args.repeat}\n")

    runs = []
    for i in range(args.repeat):
        for name in names:
            r = run_task(TASKS_DIR / name, lambda m, t: llm.complete(model, m, t), budget)
            r["run"] = i + 1
            runs.append(r)
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {name:<20} {r['turn_seconds']:7.1f}s  "
                  f"{r['model_calls']:2d} model calls  {r['tool_calls']:2d} tool calls"
                  + (f"  ({r['error']})" if r.get("error") else ""))

    summary = summarize(runs)
    print(f"\nSuccess rate: {summary['passed']}/{summary['tasks_run']} ({summary['success_rate']:.0%})")
    print(f"Time per turn: mean {summary['turn_seconds_mean']:.1f}s, median {summary['turn_seconds_median']:.1f}s, "
          f"max {summary['turn_seconds_max']:.1f}s")
    if summary["seconds_per_model_call"] is not None:
        print(f"Model calls per turn: {summary['model_calls_per_turn']}, "
              f"{summary['seconds_per_model_call']:.2f}s per call")

    if args.out:
        report = {"bot": "python", "model": model, "url": llm.BASE_URL,
                  "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "summary": summary, "runs": runs}
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
