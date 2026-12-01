"""File and shell tools the code bot can call, confined to a project root.

Reads run freely; anything that changes files or runs a command shows what it
will do and asks for confirmation first.
"""
import difflib
import fnmatch
import json
import re
import subprocess
from pathlib import Path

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


def _truncate(text, limit=MAX_OUTPUT_CHARS):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _confirm(prompt):
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _print_diff(rel, old, new):
    diff = difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{rel}", tofile=f"b/{rel}",
    )
    for line in diff:
        if line.startswith(("+++", "---")):
            color = "\033[1m"
        elif line.startswith("+"):
            color = "\033[32m"
        elif line.startswith("-"):
            color = "\033[31m"
        else:
            color = ""
        print(f"{color}{line.rstrip(chr(10))}\033[0m" if color else line.rstrip("\n"))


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

    def run(self, name, raw_args):
        """Run a tool call and return its result as a string for the model."""
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return f"Error: arguments were not valid JSON: {e}"
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return f"Error: unknown tool {name}"
        try:
            return _truncate(fn(**args))
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except (ToolError, OSError, re.error) as e:
            return f"Error: {e}"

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
        count = old.count(old_str)
        if count != 1:
            raise ToolError(f"old_str appears {count} times in {path}; it must appear exactly once")
        return self._apply(p, old, old.replace(old_str, new_str, 1))

    def tool_write_file(self, path, content):
        p = self._resolve(path)
        old = p.read_text() if p.exists() else ""
        return self._apply(p, old, content)

    def _apply(self, p, old, new):
        rel = self._rel(p)
        print(f"\nProposed change to {rel}:")
        _print_diff(rel, old, new)
        if not _confirm(f"Apply this change to {rel}?"):
            return "The user declined this change. Ask them what they want instead."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new)
        return f"Wrote {rel}."

    def tool_run_command(self, command):
        print(f"\nThe model wants to run in {self.root}:\n  $ {command}")
        if not _confirm("Run it?"):
            return "The user declined to run this command."
        try:
            proc = subprocess.run(
                command, shell=True, cwd=self.root, capture_output=True,
                text=True, timeout=COMMAND_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {COMMAND_TIMEOUT}s."
        out = proc.stdout + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
        print(_truncate(out, 2000))
        return f"exit code {proc.returncode}\n{out}"
