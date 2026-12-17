"""Typed tool registry with per-agent permission scopes.

Tools never accept a user id from the LLM: the customer is bound by ToolContext, so an agent
(or an injected prompt) cannot touch another customer's data.
"""
import logging
from dataclasses import dataclass
from typing import Any, Callable

from app.core.config import get_settings
from app.db.models import Charge, Email, Refund, Ticket, ToolCall, User
from app.db.session import session_scope
from app.memory.store import get_store

log = logging.getLogger(__name__)


class ToolError(Exception):
    pass


class ApprovalRequired(ToolError):
    pass


@dataclass
class ToolContext:
    thread_id: str
    user_id: int
    agent: str
    approved: bool = False
    approver: str = "auto"


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]
    fn: Callable[..., dict]
    requires_approval: Callable[[dict], bool] | None = None


def _duplicates(rows: list[dict]) -> list[str]:
    seen, dups = {}, []
    for r in sorted(rows, key=lambda x: x["date"]):
        key = (r["amount"], r["description"])
        if key in seen:
            dups.append(r["id"])
        seen[key] = r["id"]
    return dups


# ---- tool implementations -------------------------------------------------
def lookup_customer(ctx: ToolContext) -> dict:
    with session_scope() as s:
        u = s.get(User, ctx.user_id)
        return {"id": u.id, "email": u.email, "name": u.name, "plan": u.plan}


def list_charges(ctx: ToolContext) -> dict:
    with session_scope() as s:
        rows = s.query(Charge).filter(Charge.user_id == ctx.user_id).order_by(Charge.created_at.desc()).limit(20).all()
        charges = [
            {"id": c.id, "amount": c.amount, "description": c.description, "date": c.created_at.isoformat(), "refunded": c.refunded}
            for c in rows
        ]
    return {"charges": charges, "duplicates": _duplicates(charges)}


def search_kb(ctx: ToolContext, query: str) -> dict:
    hits = get_store().query("support_kb", query, 2)
    return {"results": [{"id": h.id, "text": h.text, "score": round(h.score, 3)} for h in hits]}


def create_ticket(ctx: ToolContext, subject: str, body: str = "") -> dict:
    with session_scope() as s:
        t = Ticket(user_id=ctx.user_id, subject=subject[:300], body=body)
        s.add(t)
        s.flush()
        return {"ticket_id": t.id, "status": "open"}


def issue_refund(ctx: ToolContext, charge_id: str, amount: float, reason: str = "") -> dict:
    s_ = get_settings()
    if amount > s_.refund_approval_threshold and not ctx.approved:  # defence in depth
        raise ApprovalRequired(f"refund of {amount} needs human approval")
    with session_scope() as s:
        c = s.get(Charge, charge_id)
        if not c or c.user_id != ctx.user_id:
            raise ToolError("charge not found for this customer")
        if c.refunded:
            raise ToolError("charge already refunded")
        if amount <= 0 or amount > c.amount:
            raise ToolError(f"invalid refund amount (charge was {c.amount})")
        c.refunded = True
        s.add(Refund(charge_id=charge_id, user_id=ctx.user_id, amount=amount, reason=reason, approved_by=ctx.approver))
    return {"charge_id": charge_id, "amount": amount, "status": "refunded"}


def send_email(ctx: ToolContext, subject: str, body: str) -> dict:  # mocked: writes to an outbox table
    with session_scope() as s:
        u = s.get(User, ctx.user_id)
        s.add(Email(to=u.email, subject=subject, body=body))
    return {"sent": True}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("lookup_customer", "Get the current customer's profile.", {}, lookup_customer),
        Tool("list_charges", "List the customer's recent charges and flag duplicates.", {}, list_charges),
        Tool("search_kb", "Search the knowledge base.", {"query": "str"}, search_kb),
        Tool("create_ticket", "Open an engineering/support ticket.", {"subject": "str", "body": "str"}, create_ticket),
        Tool(
            "issue_refund", "Refund a charge. Amounts above the threshold need human approval.",
            {"charge_id": "str", "amount": "float", "reason": "str"}, issue_refund,
            requires_approval=lambda a: float(a.get("amount", 0)) > get_settings().refund_approval_threshold,
        ),
        Tool("send_email", "Email the customer.", {"subject": "str", "body": "str"}, send_email),
    ]
}

AGENT_SCOPES: dict[str, list[str]] = {
    "triage": ["lookup_customer"],
    "billing": ["lookup_customer", "list_charges", "send_email"],
    "tech": ["search_kb", "create_ticket", "send_email"],
    "refund": ["list_charges", "issue_refund", "send_email"],
}


def describe_tools(agent: str) -> str:
    return "\n".join(f"- {n}({', '.join(f'{k}: {v}' for k, v in TOOLS[n].params.items())}): {TOOLS[n].description}" for n in AGENT_SCOPES[agent])


def needs_approval(tool: str, args: dict) -> bool:
    t = TOOLS.get(tool)
    return bool(t and t.requires_approval and t.requires_approval(args))


def call_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> dict:
    """Execute a tool with scope checking and audit logging. Never raises for tool-level failures."""
    status, result = "ok", {}
    try:
        if name not in AGENT_SCOPES.get(ctx.agent, []):
            status, result = "denied", {"error": f"agent '{ctx.agent}' may not use '{name}'"}
        else:
            args = {k: v for k, v in args.items() if k in TOOLS[name].params}
            result = TOOLS[name].fn(ctx, **args)
    except ApprovalRequired as e:
        status, result = "denied", {"error": str(e)}
    except (ToolError, TypeError, ValueError) as e:
        status, result = "error", {"error": str(e)}
    with session_scope() as s:
        s.add(ToolCall(thread_id=ctx.thread_id, agent=ctx.agent, tool=name, args=args, result=result, status=status))
    return result
