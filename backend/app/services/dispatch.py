"""Where jobs run: Celery when Redis is configured, inline in tests, else a local thread."""
import logging
import threading

from app.core.config import get_settings

log = logging.getLogger(__name__)


def dispatch_turn(thread_id: str, text: str | None = None, resume: dict | None = None) -> None:
    s = get_settings()
    if s.redis_url and not s.sync_execution:
        from app.workers.tasks import run_turn_task

        run_turn_task.delay(thread_id, text, resume)
        return
    from app.services.runner import run_turn

    if s.sync_execution:
        run_turn(thread_id, text, resume)
    else:
        threading.Thread(target=run_turn, args=(thread_id, text, resume), daemon=True).start()


def notify_reviewer(approval_id: int) -> None:
    s = get_settings()
    if s.redis_url and not s.sync_execution:
        from app.workers.tasks import notify_reviewer_task

        notify_reviewer_task.delay(approval_id)
    else:
        log.info("approval %s waiting for a reviewer", approval_id)
