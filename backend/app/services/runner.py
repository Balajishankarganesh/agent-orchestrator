"""Runs one conversation turn (or a resume after human input) and persists the outcome."""
import logging

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.db.models import Approval, Message, Thread, User, now
from app.db.session import session_scope
from app.graph.builder import get_graph
from app.services.events import emit

log = logging.getLogger(__name__)


def _set_status(thread_id: str, status: str, **fields) -> None:
    with session_scope() as s:
        t = s.get(Thread, thread_id)
        t.status = status
        for k, v in fields.items():
            setattr(t, k, v)


def run_turn(thread_id: str, text: str | None = None, resume: dict | None = None) -> dict:
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    with session_scope() as s:
        t = s.get(Thread, thread_id)
        u = s.get(User, t.user_id)
        user_id, email = u.id, u.email
    _set_status(thread_id, "running")
    emit(thread_id, "status", {"status": "running"})
    try:
        if resume is not None:
            inp = Command(resume=resume)
        else:
            inp = {"messages": [HumanMessage(content=text)], "thread_id": thread_id, "user_id": user_id, "email": email}
        for _ in graph.stream(inp, cfg, stream_mode="updates"):
            pass
        state = graph.get_state(cfg)
        interrupts = [i for task in state.tasks for i in task.interrupts]
        if interrupts:
            payload = interrupts[0].value
            with session_scope() as s:
                a = Approval(thread_id=thread_id, kind=payload["kind"], payload=payload)
                s.add(a)
                s.flush()
                aid = a.id
            _set_status(thread_id, "waiting_approval", escalated=True)
            emit(thread_id, "approval_requested", {"approval_id": aid, **payload})
            from app.services.dispatch import notify_reviewer

            notify_reviewer(aid)
            return {"status": "waiting_approval", "approval_id": aid}
        final = state.values.get("final", "")
        escalated = "human" in state.values.get("done", [])
        with session_scope() as s:
            s.add(Message(thread_id=thread_id, role="human" if escalated else "assistant", content=final))
        _set_status(thread_id, "idle", resolved=True)
        emit(thread_id, "final", {"reply": final, "escalated": escalated})
        return {"status": "idle", "reply": final}
    except Exception as e:  # noqa: BLE001
        log.exception("turn failed")
        _set_status(thread_id, "error")
        emit(thread_id, "error", {"message": f"{type(e).__name__}: {e}"})
        return {"status": "error"}


def new_thread(email: str, name: str = "") -> Thread:
    import uuid

    with session_scope() as s:
        u = s.query(User).filter_by(email=email.lower()).first()
        if not u:
            u = User(email=email.lower(), name=name or email.split("@")[0])
            s.add(u)
            s.flush()
        t = Thread(id=str(uuid.uuid4()), user_id=u.id, updated_at=now())
        s.add(t)
        s.flush()
        return t
