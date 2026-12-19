from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TaskStatus(str, Enum):
    TODO = "todo"
    IN_PROGRESS = "in_progress"
    DONE = "done"


class Task(BaseModel):
    id: str
    title: str
    date: Optional[str] = None
    duration_minutes: Optional[int] = Field(default=None, gt=0)
    priority: Priority = Priority.MEDIUM
    deadline: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    is_fixed: bool = False
    status: TaskStatus = TaskStatus.TODO


class TaskExtractionResult(BaseModel):
    tasks: list[Task] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
