import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy import func

from app.core.config import get_settings
from app.core.security import detect_injection, setup_logging
from app.db.models import Approval, AgentRun, Event, Message, Thread, ToolCall, User
from app.db.session import init_db, session_scope
from app.memory.longterm import list_memories
from app.services.dispatch import dispatch_turn
from app.services.runner import new_thread


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    init_db()
    yield


app = FastAPI(title="Agent Orchestration System", lifespan=lifespan)


def reviewer_auth(x_reviewer_token: str = Header(default="")):
    tok = get_settings().reviewer_token
    if tok and x_reviewer_token != tok:
        raise HTTPException(401, "invalid reviewer token")


class ThreadIn(BaseModel):
    email: str
    name: str = ""


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class DecisionIn(BaseModel):
    decision: str = Field(pattern="^(approve|reject|edit|reply)$")
    note: str = ""
    edited_amount: float | None = None
    message: str = ""  # human reply for handoffs
    reviewer: str = "reviewer"


def _iso(d):
    return d.isoformat() if d else None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/threads", status_code=201)
def create_thread(body: ThreadIn):
    t = new_thread(body.email, body.name)
    return {"thread_id": t.id, "user_id": t.user_id}


@app.get("/threads")
def list_threads(limit: int = 50):
    with session_scope() as s:
        rows = s.query(Thread, User).join(User, User.id == Thread.user_id).order_by(Thread.updated_at.desc()).limit(limit).all()
        return [{"id": t.id, "email": u.email, "status": t.status, "escalated": t.escalated, "updated_at": _iso(t.updated_at)} for t, u in rows]


@app.post("/threads/{thread_id}/messages", status_code=202)
def post_message(thread_id: str, body: MessageIn):
    with session_scope() as s:
        t = s.get(Thread, thread_id)
        if not t:
            raise HTTPException(404, "thread not found")
        if t.status in ("running", "waiting_approval"):
            raise HTTPException(409, f"thread is {t.status}")
        s.add(Message(thread_id=thread_id, role="user", content=body.content))
        if not t.title:
            t.title = body.content[:80]
        t.status = "running"
    dispatch_turn(thread_id, text=body.content)
    return {"accepted": True, "flagged": detect_injection(body.content)}


@app.get("/threads/{thread_id}")
def get_thread(thread_id: str, include_trace: bool = True):
    with session_scope() as s:
        t = s.get(Thread, thread_id)
        if not t:
            raise HTTPException(404, "thread not found")
        out = {
            "id": t.id, "status": t.status, "escalated": t.escalated, "resolved": t.resolved,
            "messages": [{"role": m.role, "content": m.content, "at": _iso(m.created_at)}
                         for m in s.query(Message).filter_by(thread_id=thread_id).order_by(Message.id)],
        }
        if include_trace:
            out["runs"] = [
                {"agent": r.agent, "model": r.model, "output": r.output, "tokens": r.input_tokens + r.output_tokens,
                 "cost_usd": r.cost_usd, "latency_ms": r.latency_ms}
                for r in s.query(AgentRun).filter_by(thread_id=thread_id).order_by(AgentRun.id)
            ]
            out["tool_calls"] = [
                {"agent": c.agent, "tool": c.tool, "args": c.args, "result": c.result, "status": c.status}
                for c in s.query(ToolCall).filter_by(thread_id=thread_id).order_by(ToolCall.id)
            ]
        return out


@app.get("/threads/{thread_id}/events")
def get_events(thread_id: str, after: int = 0):
    with session_scope() as s:
        rows = s.query(Event).filter(Event.thread_id == thread_id, Event.id > after).order_by(Event.id).all()
        return [{"id": e.id, "type": e.type, "payload": e.payload, "at": _iso(e.created_at)} for e in rows]


@app.websocket("/ws/threads/{thread_id}")
async def ws_thread(ws: WebSocket, thread_id: str):
    """Streams agent steps live (events are appended by whichever process runs the graph)."""
    await ws.accept()
    last = 0
    try:
        while True:
            for e in get_events(thread_id, last):
                last = e["id"]
                await ws.send_json(e)
            await asyncio.sleep(0.3)
    except WebSocketDisconnect:
        pass


@app.get("/approvals", dependencies=[Depends(reviewer_auth)])
def list_approvals(status: str = "pending"):
    with session_scope() as s:
        q = s.query(Approval)
        if status != "all":
            q = q.filter(Approval.status == status)
        return [
            {"id": a.id, "thread_id": a.thread_id, "kind": a.kind, "payload": a.payload, "status": a.status,
             "reviewer": a.reviewer, "note": a.note, "created_at": _iso(a.created_at), "decided_at": _iso(a.decided_at)}
            for a in q.order_by(Approval.id.desc()).limit(100)
        ]


@app.post("/approvals/{approval_id}/decision", dependencies=[Depends(reviewer_auth)])
def decide(approval_id: int, body: DecisionIn):
    with session_scope() as s:
        a = s.get(Approval, approval_id)
        if not a:
            raise HTTPException(404, "approval not found")
        if a.status != "pending":
            raise HTTPException(409, f"already {a.status}")
        if a.kind == "handoff" and body.decision != "reply":
            raise HTTPException(422, "handoffs need decision='reply' with a message")
        if a.kind == "refund_approval" and body.decision == "reply":
            raise HTTPException(422, "refund approvals take approve | reject | edit")
        if body.decision == "edit" and body.edited_amount is None:
            raise HTTPException(422, "edit needs edited_amount")
        a.status = {"approve": "approved", "reject": "rejected", "edit": "edited", "reply": "answered"}[body.decision]
        a.reviewer, a.note, a.decided_at = body.reviewer, body.note or body.message, datetime.now(timezone.utc).replace(tzinfo=None)
        thread_id = a.thread_id
    resume = {"decision": body.decision, "note": body.note, "edited_amount": body.edited_amount,
              "reviewer": body.reviewer, "message": body.message}
    dispatch_turn(thread_id, resume=resume)
    return {"ok": True}


@app.get("/memory/{email}")
def memory(email: str):
    with session_scope() as s:
        u = s.query(User).filter_by(email=email.lower()).first()
        if not u:
            raise HTTPException(404, "unknown customer")
        uid = u.id
    return list_memories(uid)


@app.get("/metrics")
def metrics():
    with session_scope() as s:
        threads = s.query(func.count(Thread.id)).scalar() or 0
        escalated = s.query(func.count(Thread.id)).filter(Thread.escalated.is_(True)).scalar() or 0
        resolved = s.query(func.count(Thread.id)).filter(Thread.resolved.is_(True)).scalar() or 0
        cost = s.query(func.coalesce(func.sum(AgentRun.cost_usd), 0.0)).scalar()
        lat = s.query(func.avg(AgentRun.latency_ms)).scalar() or 0
        tokens = s.query(func.coalesce(func.sum(AgentRun.input_tokens + AgentRun.output_tokens), 0)).scalar()
        by_agent = s.query(AgentRun.agent, func.count(AgentRun.id)).group_by(AgentRun.agent).all()
        pending = s.query(func.count(Approval.id)).filter(Approval.status == "pending").scalar() or 0
    return {
        "threads": threads, "escalation_rate": escalated / threads if threads else 0,
        "resolution_rate": resolved / threads if threads else 0, "total_cost_usd": round(float(cost), 4),
        "avg_latency_ms": round(float(lat), 1), "total_tokens": int(tokens), "pending_approvals": pending,
        "runs_by_agent": dict(by_agent),
    }
