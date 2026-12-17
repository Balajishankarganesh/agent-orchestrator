import logging

from app.db.models import Approval, Email
from app.db.session import session_scope
from app.workers.celery_app import celery_app

log = logging.getLogger(__name__)


@celery_app.task(name="app.workers.tasks.run_turn_task", bind=True, max_retries=0)
def run_turn_task(self, thread_id: str, text: str | None = None, resume: dict | None = None):
    from app.services.runner import run_turn

    return run_turn(thread_id, text, resume)


@celery_app.task(name="app.workers.tasks.notify_reviewer_task")
def notify_reviewer_task(approval_id: int):
    """Notify reviewers (mock: writes to the email outbox; swap for Slack/SMTP)."""
    with session_scope() as s:
        a = s.get(Approval, approval_id)
        if a:
            s.add(Email(to="reviewers@example.com", subject=f"[Approval needed] {a.kind} #{a.id}", body=str(a.payload)))
    log.info("notified reviewers about approval %s", approval_id)


@celery_app.task(name="app.workers.tasks.cleanup_memories_task")
def cleanup_memories_task():
    from app.memory.longterm import cleanup_expired

    n = cleanup_expired()
    log.info("expired %d memories", n)
    return n
