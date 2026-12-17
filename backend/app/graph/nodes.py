import json
import logging
import time

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from app.core.config import get_settings
from app.core.security import detect_injection
from app.graph.schemas import AGENTS, AgentAction, FinalReply, MemoryFacts, RouteDecision
from app.graph.state import State
from app.llm.providers import get_llm
from app.memory import longterm
from app.services.events import emit, record_run, thread_cost
from app.tools.registry import AGENT_SCOPES, ToolContext, call_tool, describe_tools, needs_approval

log = logging.getLogger(__name__)

AGENT_PROMPTS = {
    "triage": "You are the triage agent of a customer-support desk. Identify the customer and categorise the request.",
    "billing": "You are the billing specialist. Investigate charges, invoices and duplicate payments. Do NOT issue refunds.",
    "tech": "You are the technical-support specialist. Use the knowledge base; open a ticket for crashes/bugs.",
    "refund": "You are the refund specialist. Refund only genuine duplicate/erroneous charges, never more than the charge.",
}


def last_user_text(state: State) -> str:
    for m in reversed(state["messages"]):
        if m.type == "human":
            return str(m.content)
    return ""


def history_text(state: State, n: int = 6) -> str:
    return "\n".join(f"{m.type}{'/' + m.name if getattr(m, 'name', None) else ''}: {m.content}" for m in state["messages"][-n:])


# ---------------------------------------------------------------- memory in
def retrieve_memory(state: State) -> dict:
    text = last_user_text(state)
    mems = longterm.retrieve(state["user_id"], text)
    emit(state["thread_id"], "memory_recalled", {"memories": mems})
    return {
        "memories": mems, "next": "", "done": [], "outputs": {}, "steps": 0, "pending": None,
        "escalate_reason": "", "final": "", "flagged": detect_injection(text),
    }


# ---------------------------------------------------------------- supervisor
def supervisor(state: State) -> dict:
    s, tid = get_settings(), state["thread_id"]
    steps, done = state["steps"] + 1, state["done"]
    reason = state.get("escalate_reason", "")
    if state.get("flagged") and "human" not in done:
        reason = "possible prompt injection detected"
    elif steps > s.max_steps:
        reason = "max steps reached without resolution"
    elif thread_cost(tid) > s.max_thread_cost_usd:
        reason = "cost cap exceeded for this thread"
    if reason and "human" not in done:
        emit(tid, "supervisor", {"next": "human", "reason": reason})
        return {"next": "human", "steps": steps, "escalate_reason": reason}

    ctx = {"text": last_user_text(state), "done": done, "outputs": state["outputs"], "escalate_reason": ""}
    system = (
        "You are the supervisor of a customer-support team. Specialists: triage (identify customer; always first), "
        "billing (charges/invoices), tech (app problems), refund (issue refunds). Choose the next node. "
        "Use 'human' if the customer asks for a person or is angry. Use 'FINISH' when every part of the request is handled. "
        "Never route to a specialist already in the done list."
    )
    prompt = (
        f"Customer memories: {state['memories']}\nConversation:\n{history_text(state)}\n"
        f"Done this turn: {done}\nSpecialist outputs: {json.dumps(state['outputs'])}"
    )
    t0 = time.time()
    res = get_llm("supervisor").structured(RouteDecision, role="supervisor", system=system, prompt=prompt, context=ctx)
    d: RouteDecision = res.parsed
    nxt = d.next
    if nxt in AGENTS and nxt in done:  # loop detection
        nxt = "FINISH"
    record_run(tid, "supervisor", prompt, res, f"{nxt}: {d.reason}", int((time.time() - t0) * 1000))
    emit(tid, "supervisor", {"next": nxt, "reason": d.reason})
    return {"next": nxt, "steps": steps}


def route_from_supervisor(state: State) -> str:
    return state["next"]


# ---------------------------------------------------------------- specialists
def make_agent_node(name: str):
    def node(state: State) -> dict:
        s, tid = get_settings(), state["thread_id"]
        ctx = ToolContext(thread_id=tid, user_id=state["user_id"], agent=name)
        emit(tid, "agent_start", {"agent": name})
        obs: list[dict] = []
        answer, pending, escalate = "", None, ""
        system = (
            f"{AGENT_PROMPTS[name]}\nYou can call ONE tool at a time or give the final answer.\nTools:\n{describe_tools(name)}\n"
            "Answer in 1-3 plain factual sentences: no greeting, no sign-off, no placeholders. State an action as done ONLY if a tool result confirms it. "
            "Only call tools needed for the request; never send_email unless the customer asked for an email. "
            "Respond with tool+args_json to call a tool, or final_answer (and confidence) when done."
        )
        for _ in range(s.max_tool_iterations):
            prompt = (
                f"Customer memories: {state['memories']}\nOther specialists so far: {json.dumps(state['outputs'])}\n"
                f"Customer message: {last_user_text(state)}\nTool observations so far: {json.dumps(obs)}"
            )
            t0 = time.time()
            res = get_llm("agent").structured(
                AgentAction, role=name, system=system, prompt=prompt,
                context={"text": last_user_text(state), "observations": obs, "memories": state["memories"]},
            )
            act: AgentAction = res.parsed
            record_run(tid, name, prompt, res, act.final_answer or f"tool:{act.tool} {act.args_json}", int((time.time() - t0) * 1000))
            if not act.tool and not obs:
                # grounding guard: an agent must consult a tool before answering, so it cannot
                # claim actions or facts it never checked
                obs.append({"tool": "(system)", "args": {}, "result": {
                    "error": "You answered without calling a tool. Call a tool first; never claim an action was done unless a tool result confirms it."}})
                continue
            if not act.tool:
                answer = act.final_answer or ""
                if act.confidence < s.low_confidence:
                    escalate = f"{name} agent has low confidence ({act.confidence:.2f})"
                break
            try:
                args = json.loads(act.args_json or "{}")
            except json.JSONDecodeError:
                args = {}
            if act.tool in AGENT_SCOPES[name] and needs_approval(act.tool, args):
                pending = {"agent": name, "tool": act.tool, "args": args}
                answer = f"Waiting for human approval to run {act.tool}."
                break
            result = call_tool(ctx, act.tool, args)
            obs.append({"tool": act.tool, "args": args, "result": result})
            emit(tid, "tool_call", {"agent": name, "tool": act.tool, "args": args, "result": result})
        else:
            escalate = f"{name} agent exceeded its tool-call limit"
        outputs = {**state["outputs"], name: answer}
        emit(tid, "agent_output", {"agent": name, "output": answer})
        out = {"outputs": outputs, "pending": pending, "messages": [AIMessage(content=answer, name=name)]}
        if not pending:
            out["done"] = state["done"] + [name]
        if escalate:
            out["escalate_reason"] = escalate
        return out

    node.__name__ = f"{name}_node"
    return node


def after_agent(state: State) -> str:
    return "approval_gate" if state.get("pending") else "supervisor"


# ---------------------------------------------------------------- human in the loop
def approval_gate(state: State) -> dict:
    """Pause the graph until a reviewer approves / rejects / edits the sensitive action."""
    p, tid = state["pending"], state["thread_id"]
    decision = interrupt({"kind": "refund_approval", "agent": p["agent"], "tool": p["tool"], "args": p["args"],
                          "summary": state["outputs"]})
    action = decision.get("decision", "reject")
    note, reviewer = decision.get("note", ""), decision.get("reviewer", "reviewer")
    if action in ("approve", "edit"):
        args = dict(p["args"])
        if action == "edit" and decision.get("edited_amount") is not None:
            args["amount"] = float(decision["edited_amount"])
        ctx = ToolContext(thread_id=tid, user_id=state["user_id"], agent=p["agent"], approved=True, approver=reviewer)
        result = call_tool(ctx, p["tool"], args)
        if "error" in result:
            text = f"The approved action could not be completed: {result['error']}."
        else:
            text = f"Refund of ${result['amount']:.2f} issued for {result['charge_id']} after manager approval; expect it in 5-7 business days."
    else:
        text = f"The refund request was reviewed and declined by our team. {note}".strip()
    emit(tid, "approval_resolved", {"decision": action, "reviewer": reviewer, "result": text})
    return {
        "outputs": {**state["outputs"], p["agent"]: text}, "done": state["done"] + [p["agent"]], "pending": None,
        "messages": [AIMessage(content=text, name=p["agent"])],
    }


def human_node(state: State) -> dict:
    """Escalation: hand the conversation to a human, who writes the reply."""
    reply = interrupt({
        "kind": "handoff", "reason": state.get("escalate_reason") or "customer requested a human",
        "summary": state["outputs"], "last_user_message": last_user_text(state),
    })
    msg = reply.get("message", "A team member will follow up shortly.")
    emit(state["thread_id"], "human_reply", {"message": msg})
    return {"outputs": {**state["outputs"], "human": msg}, "done": state["done"] + ["human"], "escalate_reason": "",
            "messages": [AIMessage(content=msg, name="human")]}


# ---------------------------------------------------------------- finish
def responder(state: State) -> dict:
    outs = state["outputs"]
    if "human" in outs:  # a person already wrote the reply
        return {"final": outs["human"]}
    system = "Write one concise, friendly reply to the customer that combines the specialists' outputs. Do not invent facts."
    prompt = f"Customer message: {last_user_text(state)}\nSpecialist outputs: {json.dumps(outs)}\nMemories: {state['memories']}"
    t0 = time.time()
    res = get_llm("cheap").structured(FinalReply, role="responder", system=system, prompt=prompt,
                                      context={"outputs": outs, "memories": state["memories"]})
    record_run(state["thread_id"], "responder", prompt, res, res.parsed.reply, int((time.time() - t0) * 1000))
    return {"final": res.parsed.reply, "messages": [AIMessage(content=res.parsed.reply)]}


def memory_write(state: State) -> dict:
    system = ("Extract durable facts worth remembering about this customer (preferences, past issues, refunds). "
              "Skip chit-chat. Give each fact an importance 0..1.")
    prompt = f"Conversation:\n{history_text(state, 10)}\nSpecialist outputs: {json.dumps(state['outputs'])}"
    try:
        res = get_llm("cheap").structured(MemoryFacts, role="memory", system=system, prompt=prompt,
                                          context={"text": last_user_text(state), "outputs": state["outputs"]})
        record_run(state["thread_id"], "memory_writer", prompt, res, res.parsed.model_dump_json(), 0)
        facts = [(f.text, max(0.0, min(1.0, f.importance))) for f in res.parsed.facts]
        written = longterm.write(state["user_id"], state["thread_id"], facts)
        emit(state["thread_id"], "memory_written", {"facts": written})
    except Exception:  # noqa: BLE001 - memory is best-effort, never fail the turn
        log.exception("memory write failed")
    return {}
