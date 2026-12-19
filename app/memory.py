"""Persistent, isolated memory for the personal planning agent."""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

_UNSET = object()


class AgentMemory:
    """Stores conversation, tasks, schedule and one active clarification.

    The schema is backward-compatible with older memory JSON files that do not
    contain ``pending_clarification``.
    """

    def __init__(self, storage_path: str | Path | None = None):
        self.conversation_history: list[dict[str, str]] = []
        self.tasks: list[dict[str, Any]] = []
        self.schedule: list[dict[str, Any]] = []
        self.pending_clarification: dict[str, Any] | None = None
        self.storage_path = (
            Path(storage_path)
            if storage_path is not None
            else Path(__file__).with_name("memory_store.json")
        )
        self.load()

    def add_message(self, role: str, content: str) -> None:
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"نقش مکالمه معتبر نیست: {role}")
        self.conversation_history.append(
            {"role": role, "content": str(content or "")}
        )
        self.save()

    def get_messages(self) -> list[dict[str, str]]:
        return deepcopy(self.conversation_history)

    def set_tasks(self, tasks: list[dict[str, Any]]) -> None:
        self.tasks = deepcopy(list(tasks))
        self.save()

    def get_tasks(self) -> list[dict[str, Any]]:
        return deepcopy(self.tasks)

    def add_task(self, task: dict[str, Any]) -> None:
        self.tasks.append(deepcopy(task))
        self.save()

    def set_schedule(self, schedule: list[dict[str, Any]]) -> None:
        self.schedule = deepcopy(list(schedule))
        self.save()

    def get_schedule(self) -> list[dict[str, Any]]:
        return deepcopy(self.schedule)

    def set_pending_clarification(
        self, pending: dict[str, Any] | None
    ) -> None:
        self.pending_clarification = deepcopy(pending)
        self.save()

    def get_pending_clarification(self) -> dict[str, Any] | None:
        return deepcopy(self.pending_clarification)

    def update_state(
        self,
        *,
        tasks: list[dict[str, Any]] | None = None,
        schedule: list[dict[str, Any]] | None = None,
        pending_clarification: dict[str, Any] | None | object = _UNSET,
    ) -> None:
        """Update related state in a single durable write.

        ``_UNSET`` means retain the previous pending clarification; explicit
        ``None`` means clear it.
        """
        if tasks is not None:
            self.tasks = deepcopy(list(tasks))
        if schedule is not None:
            self.schedule = deepcopy(list(schedule))
        if pending_clarification is not _UNSET:
            self.pending_clarification = deepcopy(pending_clarification)
        self.save()

    def _serialize(self) -> dict[str, Any]:
        return {
            "conversation_history": self.conversation_history,
            "tasks": self.tasks,
            "schedule": self.schedule,
            "pending_clarification": self.pending_clarification,
        }

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._serialize(), ensure_ascii=False, indent=2)

        # Atomic replacement prevents a partially written memory file.
        fd, temp_name = tempfile.mkstemp(
            prefix=f"{self.storage_path.name}.",
            suffix=".tmp",
            dir=str(self.storage_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_name, self.storage_path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def load(self) -> None:
        if not self.storage_path.exists():
            return
        with self.storage_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("ساختار فایل حافظه معتبر نیست.")
        self.conversation_history = deepcopy(data.get("conversation_history", []))
        self.tasks = deepcopy(data.get("tasks", []))
        self.schedule = deepcopy(data.get("schedule", []))
        pending = data.get("pending_clarification")
        self.pending_clarification = deepcopy(pending) if isinstance(pending, dict) else None

    def clear(self) -> None:
        self.conversation_history = []
        self.tasks = []
        self.schedule = []
        self.pending_clarification = None
        self.save()
