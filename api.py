#!/usr/bin/env python3
"""REST API for the code bot, built with FastAPI.

Each session is a conversation about one project folder. Sending a message runs
the model and its read-only tools; when the model wants to edit a file or run a
command, the response has status "needs_approval" with a diff or the command,
and nothing happens until you POST an approval.

Usage:
  pip install -r requirements.txt
  export VLLM_URL=http://<gpu-host>:8000/v1
  python api.py ~/code/myproject                    # serves on 127.0.0.1:8080
  CODEBOT_API_TOKEN=secret python api.py ...        # require "Authorization: Bearer secret"

Web UI at http://127.0.0.1:8080/, interactive API docs at /docs.
"""
import argparse
import os
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

import llm
from agent import Agent, AgentBusy, estimate_tokens
from tools import Toolbox

CONTEXT_BUDGET = int(os.environ.get("CONTEXT_BUDGET", "24000"))
WEB_UI = Path(__file__).parent / "web" / "index.html"


class MessageIn(BaseModel):
    content: str


class ApprovalIn(BaseModel):
    approve: bool


class Session:
    def __init__(self, agent):
        self.agent = agent
        self.lock = threading.Lock()  # one request at a time per session


def create_app(root, complete, model, token=None):
    """complete(messages, tools) -> (content, tool_calls) makes one model call."""
    root = Path(root).resolve()
    sessions = {}
    sessions_lock = threading.Lock()

    def check_token(authorization: str = Header(default="")):
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong bearer token")

    app = FastAPI(title="Code bot API")
    # Everything except the static web UI needs the token; the page asks for it.
    api = APIRouter(dependencies=[Depends(check_token)])

    @app.get("/", include_in_schema=False)
    def web_ui():
        return FileResponse(WEB_UI)

    def get_session(session_id):
        with sessions_lock:
            s = sessions.get(session_id)
        if s is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such session")
        return s

    def step(s, fn, *args):
        """Run one agent step under the session lock, mapping errors to HTTP."""
        if not s.lock.acquire(blocking=False):
            raise HTTPException(status.HTTP_409_CONFLICT, "session is busy with another request")
        try:
            return fn(*args)
        except AgentBusy as e:
            raise HTTPException(status.HTTP_409_CONFLICT, str(e))
        except Exception as e:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"model request failed: {e}")
        finally:
            s.lock.release()

    @api.get("/health")
    def health():
        return {"status": "ok", "model": model, "root": str(root)}

    @api.post("/sessions", status_code=status.HTTP_201_CREATED)
    def create_session():
        session_id = uuid.uuid4().hex
        agent = Agent(complete, Toolbox(root), CONTEXT_BUDGET)
        with sessions_lock:
            sessions[session_id] = Session(agent)
        return {"id": session_id, "root": str(root)}

    @api.get("/sessions/{session_id}")
    def read_session(session_id: str):
        agent = get_session(session_id).agent
        return {
            "id": session_id,
            "messages": agent.messages,
            "pending": agent.pending[1].to_dict() if agent.pending else None,
            "context_tokens": estimate_tokens(agent.messages),
            "context_budget": CONTEXT_BUDGET,
        }

    @api.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_session(session_id: str):
        with sessions_lock:
            if sessions.pop(session_id, None) is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "no such session")

    @api.post("/sessions/{session_id}/messages")
    def send_message(session_id: str, body: MessageIn):
        s = get_session(session_id)
        return step(s, s.agent.send, body.content)

    @api.post("/sessions/{session_id}/approval")
    def approve(session_id: str, body: ApprovalIn):
        s = get_session(session_id)
        return step(s, s.agent.resolve, body.approve)

    app.include_router(api)
    return app


def main():
    parser = argparse.ArgumentParser(description="REST API for the code bot.")
    parser.add_argument("root", nargs="?", default=".", help="project folder (default: current directory)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"{root} is not a directory")
    try:
        model = llm.resolve_model()
    except Exception as e:
        raise SystemExit(f"Could not reach vLLM at {llm.BASE_URL}: {e}")
    token = os.environ.get("CODEBOT_API_TOKEN")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("Warning: listening beyond localhost without CODEBOT_API_TOKEN; anyone who can "
              "reach this port can approve edits and commands.")

    import uvicorn
    app = create_app(root, lambda messages, tools: llm.complete(model, messages, tools), model, token)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
