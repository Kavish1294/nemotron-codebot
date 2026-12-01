"""File and shell tools the code bot can call, confined to a project root.

Reads run immediately. Anything that changes files or runs a command comes back
as a Pending action with a preview (a diff or the command), and only happens
when the caller approves it.
"""
import difflib
import fnmatch
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

MAX_OUTPUT_CHARS = 20_000
MAX_LIST_ENTRIES = 500
MAX_SEARCH_HITS = 200
COMMAND_TIMEOUT = 120
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "dist", "build"}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory in the project, recursively. Skips .git, node_modules, virtualenvs and build output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory relative to the project root. Default: '.'"},
                    "pattern": {"type": "string", "description": "Optional glob on the file name, e.g. '*.py'"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with line numbers. Use start_line/end_line for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "description": "1-indexed, inclusive"},
                    "end_line": {"type": "integer", "description": "1-indexed, inclusive"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search file contents with a regular expression. Returns path:line: text for each match.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regular expression"},
                    "path": {"type": "string", "description": "Directory to search. Default: '.'"},
                    "glob": {"type": "string", "description": "Optional glob on the file name, e.g. '*.py'"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact snippet in a file. old_str must appear exactly once; include enough surrounding lines to make it unique. The user must approve the change.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a file or overwrite it entirely. Prefer edit_file for changes to existing files. The user must approve the change.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": f"Run a shell command in the project root, e.g. tests or a linter. Times out after {COMMAND_TIMEOUT}s. The user must approve it.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


class ToolError(Exception):
    pass


@dataclass
class Pending:
    """A tool call that needs the user's approval before it runs."""
    tool: str
    arguments: dict
    question: str  # e.g. "Apply this change to calc.py?"
    preview: str   # unified diff, or the command to run
    apply: Callable[[], str] = field(repr=False)

    def to_dict(self):
        return {"tool": self.tool, "arguments": self.arguments,
                "question": self.question, "preview": self.preview}


def _truncate(text, limit=MAX_OUTPUT_CHARS):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _diff(rel, old, new):
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{rel}", tofile=f"b/{rel}",
    ))


class Toolbox:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def _resolve(self, path):
        p = (self.root / (path or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"{path} is outside the project root {self.root}")
        return p

    def _rel(self, p):
        return str(p.relative_to(self.root)) or "."

    def _walk(self, base, pattern=None):
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts):
                continue
            if p.is_file() and (not pattern or fnmatch.fnmatch(p.name, pattern)):
                yield p

    def prepare(self, name, raw_args):
        """Start a tool call. Returns its result string, or a Pending action
        for tools that need approval."""
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return f"Error: arguments were not valid JSON: {e}"
        if not isinstance(args, dict):
            return "Error: arguments must be a JSON object"
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return f"Error: unknown tool {name}"
        try:
            out = fn(**args)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except (ToolError, OSError, re.error) as e:
            return f"Error: {e}"
        if isinstance(out, Pending):
            out.tool, out.arguments = name, args
            out.apply = self._guard(out.apply)
            return out
        return _truncate(out)

    @staticmethod
    def _guard(apply):
        def run():
            try:
                return _truncate(apply())
            except (ToolError, OSError) as e:
                return f"Error: {e}"
        return run

    def tool_list_files(self, path=".", pattern=None):
        base = self._resolve(path)
        if not base.is_dir():
            raise ToolError(f"{path} is not a directory")
        files = []
        for p in self._walk(base, pattern):
            files.append(self._rel(p))
            if len(files) >= MAX_LIST_ENTRIES:
                files.append(f"... [stopped at {MAX_LIST_ENTRIES} entries]")
                break
        return "\n".join(files) or "(no files)"

    def tool_read_file(self, path, start_line=None, end_line=None):
        p = self._resolve(path)
        lines = p.read_text(errors="replace").splitlines()
        start = max(1, start_line or 1)
        end = min(len(lines), end_line or len(lines))
        body = "\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(start, end + 1))
        return f"{self._rel(p)} (lines {start}-{end} of {len(lines)})\n{body}"

    def tool_search(self, pattern, path=".", glob=None):
        regex = re.compile(pattern)
        base = self._resolve(path)
        hits = []
        for p in self._walk(base, glob):
            try:
                text = p.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{self._rel(p)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return "\n".join(hits) + f"\n... [stopped at {MAX_SEARCH_HITS} matches]"
        return "\n".join(hits) or "(no matches)"

    def tool_edit_file(self, path, old_str, new_str):
        p = self._resolve(path)
        old = p.read_text()
        count = old.count(old_str) if old_str else 0
        if count != 1:
            raise ToolError(f"old_str appears {count} times in {path}; it must appear exactly once")
        return self._change(p, old, old.replace(old_str, new_str, 1))

    def tool_write_file(self, path, content):
        p = self._resolve(path)
        old = p.read_text() if p.exists() else ""
        return self._change(p, old, content)

    def _change(self, p, old, new):
        rel = self._rel(p)

        def apply():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(new)
            return f"Wrote {rel}."

        return Pending("", {}, f"Apply this change to {rel}?", _diff(rel, old, new), apply)

    def tool_run_command(self, command):
        def apply():
            try:
                proc = subprocess.run(
                    command, shell=True, cwd=self.root, capture_output=True,
                    text=True, timeout=COMMAND_TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                return f"Command timed out after {COMMAND_TIMEOUT}s."
            out = proc.stdout + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
            return f"exit code {proc.returncode}\n{out}"

        return Pending("", {}, f"Run this command in {self.root}?", command, apply)
