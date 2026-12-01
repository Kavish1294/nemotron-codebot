#!/usr/bin/env python3
"""Terminal code assistant backed by a vLLM-served model (Nemotron 3 Ultra or Gemma 4 31B).

The model can list, read and search files in a project folder, and propose
edits or shell commands, which you approve before they happen.

Usage:
  pip install -r requirements.txt
  export VLLM_URL=http://<gpu-host>:8000/v1   # default: http://localhost:8000/v1
  python codebot.py [project_dir]             # default project_dir: current directory
  MODEL=gemma-4-31b python codebot.py         # pick a served model explicitly

Commands inside the chat:
  /add <path>   attach a file's contents to the conversation
  /save <path>  write the last code block from the reply to a file
  /context      show how much of the context budget is in use
  /clear        reset the conversation
  /exit         quit
"""
import os
import re
import sys
from pathlib import Path

import llm
from agent import Agent, estimate_tokens
from llm import DIM, RESET
from tools import Toolbox

# Keep the prompt under this many tokens; old turns are dropped past it.
# Gemma's preset serves 32K, so leave room for the reply.
CONTEXT_BUDGET = int(os.environ.get("CONTEXT_BUDGET", "24000"))


def confirm(prompt):
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def print_diff(diff):
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            color = "\033[1m"
        elif line.startswith("+"):
            color = "\033[32m"
        elif line.startswith("-"):
            color = "\033[31m"
        else:
            color = ""
        print(f"{color}{line}{RESET}" if color else line)


def show_event(kind, data):
    if kind == "tool_call":
        print(f"{DIM}-> {data['name']}({data['arguments']}){RESET}")
    elif kind == "tool_result" and data["name"] == "run_command" and not data["result"].startswith("The user declined"):
        print(data["result"][:2000])
    elif kind == "trimmed":
        print(f"{DIM}[dropped {data} old turn(s) to stay under {CONTEXT_BUDGET} tokens]{RESET}")


def ask_approval(action):
    if action["tool"] == "run_command":
        print(f"\nThe model wants to run:\n  $ {action['preview']}")
        return confirm("Run it?")
    print("\nProposed change:")
    print_diff(action["preview"])
    return confirm(action["question"])


def last_code_block(text):
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else None


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not root.is_dir():
        sys.exit(f"{root} is not a directory")
    try:
        model = llm.resolve_model()
    except Exception as e:
        sys.exit(f"Could not reach vLLM at {llm.BASE_URL}: {e}")
    agent = Agent(
        lambda messages, tools: llm.stream_complete(model, messages, tools),
        Toolbox(root), CONTEXT_BUDGET, on_event=show_event,
    )
    last_reply = ""
    print(f"Code bot ({model} @ {llm.BASE_URL}), project: {root}. /exit to quit.")

    while True:
        try:
            user = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue

        if user == "/exit":
            break
        if user == "/clear":
            agent.reset()
            print("Conversation cleared.")
            continue
        if user == "/context":
            print(f"~{estimate_tokens(agent.messages)} / {CONTEXT_BUDGET} tokens")
            continue
        if user.startswith("/add "):
            path = Path(user[5:].strip()).expanduser()
            try:
                content = path.read_text()
            except OSError as e:
                print(f"Could not read {path}: {e}")
                continue
            agent.messages.append({
                "role": "user",
                "content": f"Here is the file `{path.name}`:\n```\n{content}\n```",
            })
            agent.messages.append({"role": "assistant", "content": f"Got `{path.name}`."})
            print(f"Attached {path} ({len(content)} chars).")
            continue
        if user.startswith("/save "):
            code = last_code_block(last_reply)
            if code is None:
                print("No code block in the last reply.")
                continue
            path = Path(user[6:].strip()).expanduser()
            path.write_text(code)
            print(f"Wrote {path}.")
            continue

        try:
            event = agent.send(user)
            while event["status"] == "needs_approval":
                event = agent.resolve(ask_approval(event["action"]))
            if event.get("note"):
                print(event["note"])
            last_reply = event["reply"]
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"Request failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
