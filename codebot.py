#!/usr/bin/env python3
"""Terminal code assistant backed by a vLLM-served model (Nemotron 3 Ultra or Gemma 4 31B).

Usage:
  pip install openai
  export VLLM_URL=http://<gpu-host>:8000/v1   # default: http://localhost:8000/v1
  python codebot.py                           # uses whichever model the server is serving
  MODEL=gemma-4-31b python codebot.py         # or pick one explicitly

Commands inside the chat:
  /add <path>   attach a file's contents to the conversation
  /save <path>  write the last code block from the reply to a file
  /clear        reset the conversation
  /exit         quit
"""
import os
import re
import sys
from pathlib import Path

from openai import OpenAI

BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("MODEL")
SYSTEM_PROMPT = (
    "You are an expert software engineer and coding assistant. Write correct, "
    "idiomatic, well-structured code. When you return code, put it in fenced "
    "code blocks with a language tag. Be concise; explain only what matters."
)

client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))


def resolve_model():
    if MODEL:
        return MODEL
    return client.models.list().data[0].id


def stream_reply(model, messages):
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=8192,
        stream=True,
    )
    parts = []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        print(delta, end="", flush=True)
        parts.append(delta)
    print()
    return "".join(parts)


def last_code_block(text):
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else None


def main():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    last_reply = ""
    try:
        model = resolve_model()
    except Exception as e:
        sys.exit(f"Could not reach vLLM at {BASE_URL}: {e}")
    print(f"Code bot ({model} @ {BASE_URL}). /exit to quit.")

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
            messages = messages[:1]
            print("Conversation cleared.")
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

        messages.append({"role": "user", "content": user})
        try:
            last_reply = stream_reply(model, messages)
        except Exception as e:
            messages.pop()
            print(f"Request failed: {e}", file=sys.stderr)
            continue
        messages.append({"role": "assistant", "content": last_reply})


if __name__ == "__main__":
    main()
