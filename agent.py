"""Conversation engine shared by the terminal client and the REST API.

A turn alternates model calls and tool calls until the model stops calling
tools. A tool that changes files or runs a command pauses the turn: the step
returns a "needs_approval" event, and resolve() continues the turn once the
user approves or declines.
"""
import json

from tools import TOOL_SCHEMAS, Pending

MAX_TOOL_ROUNDS = 25
SYSTEM_PROMPT = (
    "You are an expert software engineer and coding assistant working in the "
    "project at {root}. Use the tools to explore the code before answering "
    "questions about it, and to make changes the user asks for: prefer small "
    "edit_file changes over rewriting whole files, and run tests when that "
    "helps confirm a change. Write correct, idiomatic code. Be concise."
)


class AgentBusy(Exception):
    """Raised when a message is sent while an action awaits approval, or vice versa."""


def _parse_args(raw):
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return raw


def estimate_tokens(messages):
    # Rough: ~4 characters per token. Good enough for trimming decisions.
    return sum(len(json.dumps(m)) for m in messages) // 4


def trim_history(messages, budget):
    """Drop the oldest whole turns until the prompt fits budget. Returns how many.

    A turn starts at a user message, so an assistant tool call is never
    separated from its tool results. The system prompt and the current turn
    are always kept.
    """
    dropped = 0
    while estimate_tokens(messages) > budget:
        starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if len(starts) < 2:
            break
        del messages[starts[0]:starts[1]]
        dropped += 1
    return dropped


class Agent:
    def __init__(self, complete, toolbox, budget, on_event=None):
        """complete(messages, tools) -> (content, tool_calls) makes one model call.
        on_event(kind, data), if given, is told about "trimmed", "tool_call"
        and "tool_result" as they happen."""
        self.complete = complete
        self.toolbox = toolbox
        self.budget = budget
        self.on_event = on_event or (lambda kind, data: None)
        self.system = {"role": "system", "content": SYSTEM_PROMPT.format(root=toolbox.root)}
        self.reset()

    def reset(self):
        self.messages = [self.system]
        self.pending = None  # (call, Pending) awaiting approval
        self._queue = []     # tool calls from the last reply not yet run
        self._turn = None    # the user message that started the current turn
        self._rounds = 0

    def send(self, text):
        """Start a turn with a user message. Returns an event dict."""
        if self.pending:
            raise AgentBusy("an action is waiting for approval")
        self._turn = {"role": "user", "content": text}
        self.messages.append(self._turn)
        self._rounds = 0
        return self._run([])

    def resolve(self, approved):
        """Approve or decline the pending action and continue the turn."""
        if not self.pending:
            raise AgentBusy("no action is waiting for approval")
        call, action = self.pending
        self.pending = None
        result = "The user declined this action. Ask them what they want instead."
        if approved:
            try:
                result = action.apply()
            except BaseException:  # e.g. Ctrl-C during a command
                self._rollback()
                raise
        self._add_result(call, result)
        return self._run([{"tool": call["name"], "arguments": action.arguments,
                           "approved": approved, "result": result}])

    def _add_result(self, call, result):
        self.on_event("tool_result", {"name": call["name"], "result": result})
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    def _run(self, steps):
        try:
            return self._advance(steps)
        except BaseException:
            self._rollback()
            raise

    def _advance(self, steps):
        while True:
            while self._queue:
                call = self._queue.pop(0)
                self.on_event("tool_call", call)
                out = self.toolbox.prepare(call["name"], call["arguments"])
                if isinstance(out, Pending):
                    self.pending = (call, out)
                    return {"status": "needs_approval", "action": out.to_dict(), "steps": steps}
                self._add_result(call, out)
                steps.append({"tool": call["name"], "arguments": _parse_args(call["arguments"]),
                              "result": out})

            if self._rounds >= MAX_TOOL_ROUNDS:
                self._turn = None
                return {"status": "done", "reply": "", "steps": steps,
                        "note": f"stopped after {MAX_TOOL_ROUNDS} tool rounds"}
            self._rounds += 1
            dropped = trim_history(self.messages, self.budget)
            if dropped:
                self.on_event("trimmed", dropped)
            content, calls = self.complete(self.messages, TOOL_SCHEMAS)
            msg = {"role": "assistant", "content": content}
            if calls:
                msg["tool_calls"] = [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in calls
                ]
            self.messages.append(msg)
            if not calls:
                self._turn = None
                return {"status": "done", "reply": content, "steps": steps}
            self._queue = list(calls)

    def _rollback(self):
        """Remove the unfinished turn. Trimming may have shifted indices, so
        find it by identity."""
        self.pending, self._queue = None, []
        if self._turn is not None:
            for i, m in enumerate(self.messages):
                if m is self._turn:
                    del self.messages[i:]
                    break
            self._turn = None
