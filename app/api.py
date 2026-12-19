
"""HTTP API for the Personal Planning Agent.

Run from the project root:
    python -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.memory import AgentMemory


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("personal_planning_api")


APP_DIR = Path(__file__).resolve().parent
SESSION_DIR = APP_DIR / "data" / "sessions"


app = FastAPI(
    title="Personal Planning Agent API",
    version="1.0.0",
    description="API برای اتصال رابط کاربری به دستیار برنامه‌ریز شخصی",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    session_id: UUID | None = None
    message: str = Field(min_length=1, max_length=5000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tasks: list[dict[str, Any]]
    schedule: list[dict[str, Any]]


_LOCKS: dict[str, Lock] = {}
_LOCKS_GUARD = Lock()


def _session_lock(session_id: UUID) -> Lock:
    key = session_id.hex

    with _LOCKS_GUARD:
        if key not in _LOCKS:
            _LOCKS[key] = Lock()

        return _LOCKS[key]


def _load_memory(session_id: UUID) -> AgentMemory:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)

    memory_path = SESSION_DIR / f"{session_id.hex}.json"

    return AgentMemory(storage_path=memory_path)


def _state(memory: AgentMemory) -> dict[str, Any]:
    return {
        "tasks": memory.get_tasks(),
        "schedule": memory.get_schedule(),
    }


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Personal Planning Agent API is running",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "personal-planning-agent-api",
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="متن پیام نمی‌تواند خالی باشد.",
        )

    session_id = request.session_id or uuid4()

    logger.info(
        "Chat request received | session=%s | message_length=%s",
        session_id,
        len(message),
    )

    try:
        with _session_lock(session_id):
            memory = _load_memory(session_id)

            logger.info("Running agent | session=%s", session_id)

            reply = run_agent(message, memory)

            logger.info("Agent finished | session=%s", session_id)

            current_state = _state(memory)

            response = ChatResponse(
                session_id=str(session_id),
                reply=reply,
                tasks=current_state["tasks"],
                schedule=current_state["schedule"],
            )

            logger.info(
                "Chat response ready | session=%s | tasks=%s | schedule=%s",
                session_id,
                len(response.tasks),
                len(response.schedule),
            )

            return response

    except HTTPException:
        raise

    except Exception as exc:
        logger.error(
            "Chat request failed | session=%s | error=%s",
            session_id,
            str(exc),
        )

        # Print the complete traceback in the CMD window.
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="خطای داخلی هنگام پردازش پیام رخ داد. جزئیات در ترمینال ثبت شده است.",
        ) from exc


@app.get("/api/state/{session_id}")
def get_state(session_id: UUID) -> dict[str, Any]:
    try:
        with _session_lock(session_id):
            memory = _load_memory(session_id)

            return {
                "session_id": str(session_id),
                **_state(memory),
            }

    except Exception as exc:
        logger.error(
            "Could not load session state | session=%s | error=%s",
            session_id,
            str(exc),
        )

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="خطا در دریافت اطلاعات برنامه.",
        ) from exc
