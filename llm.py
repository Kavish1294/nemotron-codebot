"""Calls to vLLM's OpenAI-compatible API."""
import os

from openai import OpenAI

DIM, RESET = "\033[2m", "\033[0m"

BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))


def resolve_model():
    """MODEL from the environment, else the first model the server serves."""
    return os.environ.get("MODEL") or client.models.list().data[0].id


def complete(model, messages, tools):
    """One assistant message, no streaming. Returns (content, tool_calls)."""
    resp = client.chat.completions.create(
        model=model, messages=messages, tools=tools, temperature=0.2, max_tokens=8192,
    )
    msg = resp.choices[0].message
    calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
             for c in msg.tool_calls or []]
    return msg.content or "", calls


def stream_complete(model, messages, tools):
    """One assistant message, printed as it streams (reasoning dimmed).
    Returns (content, tool_calls)."""
    stream = client.chat.completions.create(
        model=model, messages=messages, tools=tools, temperature=0.2, max_tokens=8192, stream=True,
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
