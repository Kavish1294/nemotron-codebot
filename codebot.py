#!/usr/bin/env python3
"""Terminal code assistant backed by a vLLM-served model (Nemotron 3 Ultra or Gemma 4 31B).

The model can list, read and search files in a project folder, and propose
edits or shell commands, which you approve before they happen.

Usage:
  pip install openai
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
import json
import os
import re
import sys
from pathlib import Path

from openai import OpenAI

from tools import TOOL_SCHEMAS, Toolbox

BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("MODEL")
# Keep the prompt under this many tokens; old turns are dropped past it.
# Gemma's preset serves 32K, so leave room for the reply.
CONTEXT_BUDGET = int(os.environ.get("CONTEXT_BUDGET", "24000"))
MAX_TOOL_ROUNDS = 25
SYSTEM_PROMPT = (
    "You are an expert software engineer and coding assistant working in the "
    "project at {root}. Use the tools to explore the code before answering "
    "questions about it, and to make changes the user asks for: prefer small "
    "edit_file changes over rewriting whole files, and run tests when that "
    "helps confirm a change. Write correct, idiomatic code. Be concise."
)

DIM, RESET = "\033[2m", "\033[0m"

client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))


def resolve_model():
    if MODEL:
        return MODEL
    return client.models.list().data[0].id


def estimate_tokens(messages):
    # Rough: ~4 characters per token. Good enough for trimming decisions.
    return sum(len(json.dumps(m)) for m in messages) // 4


def trim_history(messages):
    """Drop the oldest whole turns until the prompt fits CONTEXT_BUDGET.

    A turn starts at a user message, so an assistant tool call is never
    separated from its tool results. The system prompt and the current turn
    are always kept.
    """
    dropped = 0
    while estimate_tokens(messages) > CONTEXT_BUDGET:
        starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if len(starts) < 2:
            break
        del messages[starts[0]:starts[1]]
        dropped += 1
    if dropped:
        print(f"{DIM}[dropped {dropped} old turn(s) to stay under {CONTEXT_BUDGET} tokens]{RESET}")


def stream_reply(model, messages):
    """Stream one assistant message. Returns (content, tool_calls)."""
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOL_SCHEMAS,
        temperature=0.2,
        max_tokens=8192,
        stream=True,
    )
    content, calls = [], {}
    in_reasoning = False
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        extra = delta.model_extra or {}
        reasoning = extra.get("reasoning") or extra.get("reasoning_content")
        if reasoning:
            if not in_reasoning:
                print(DIM, end="")
                in_reasoning = True
            print(reasoning, end="", flush=True)
        if delta.content:
            if in_reasoning:
                print(RESET)
                in_reasoning = False
            print(delta.content, end="", flush=True)
            content.append(delta.content)
        for tc in delta.tool_calls or []:
            call = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                call["id"] = tc.id
            if tc.function and tc.function.name:
                call["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                call["arguments"] += tc.function.arguments
    if in_reasoning:
        print(RESET, end="")
    print()
    return "".join(content), [calls[i] for i in sorted(calls)]


def run_turn(model, messages, toolbox):
    """Let the model answer, running any tools it calls, until it stops calling tools."""
    for _ in range(MAX_TOOL_ROUNDS):
        trim_history(messages)
        content, calls = stream_reply(model, messages)
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ]
        messages.append(msg)
        if not calls:
            return content
        for c in calls:
            print(f"{DIM}-> {c['name']}({c['arguments']}){RESET}")
            result = toolbox.run(c["name"], c["arguments"])
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    print(f"Stopped after {MAX_TOOL_ROUNDS} tool rounds.")
    return content


def last_code_block(text):
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else None


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not root.is_dir():
        sys.exit(f"{root} is not a directory")
    toolbox = Toolbox(root)
    system = {"role": "system", "content": SYSTEM_PROMPT.format(root=root)}
    messages = [system]
    last_reply = ""
    try:
        model = resolve_model()
    except Exception as e:
        sys.exit(f"Could not reach vLLM at {BASE_URL}: {e}")
    print(f"Code bot ({model} @ {BASE_URL}), project: {root}. /exit to quit.")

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
            messages = [system]
            print("Conversation cleared.")
            continue
        if user == "/context":
            print(f"~{estimate_tokens(messages)} / {CONTEXT_BUDGET} tokens")
            continue
        if user.startswith("/add "):
            path = Path(user[5:].strip()).expanduser()
            try:
                content = path.read_text()
            except OSError as e:
                print(f"Could not read {path}: {e}")
                continue
            messages.append({
                "role": "user",
                "content": f"Here is the file `{path.name}`:\n```\n{content}\n```",
            })
            messages.append({"role": "assistant", "content": f"Got `{path.name}`."})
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

        user_msg = {"role": "user", "content": user}
        messages.append(user_msg)
        try:
            last_reply = run_turn(model, messages, toolbox)
        except (KeyboardInterrupt, Exception) as e:
            # Roll back the unfinished turn. trim_history may have shifted
            # indices, so find the turn by identity.
            start = next(i for i, m in enumerate(messages) if m is user_msg)
            del messages[start:]
            if isinstance(e, KeyboardInterrupt):
                print("\nInterrupted.")
            else:
                print(f"Request failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
