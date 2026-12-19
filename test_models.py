
from app.models import Task, Priority

task = Task(
    id="task_001",
    title="نوشتن گزارش پروژه",
    duration_minutes=60,
    priority=Priority.HIGH
)

print(task)
print(task.model_dump())
