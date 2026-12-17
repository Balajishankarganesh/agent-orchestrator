from celery import Celery

from app.core.config import get_settings

s = get_settings()
celery_app = Celery("orchestrator", broker=s.redis_url or "memory://", backend=s.redis_url or None, include=["app.workers.tasks"])
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_time_limit=300,
    beat_schedule={
        "cleanup-expired-memories": {"task": "app.workers.tasks.cleanup_memories_task", "schedule": 3600.0},
    },
)
