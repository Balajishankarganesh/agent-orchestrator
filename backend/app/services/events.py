from app.db.models import AgentRun, Event
from app.db.session import session_scope
from app.llm.base import LLMResult


def emit(thread_id: str, type_: str, payload: dict | None = None) -> None:
    with session_scope() as s:
        s.add(Event(thread_id=thread_id, type=type_, payload=payload or {}))


def record_run(thread_id: str, agent: str, prompt: str, res: LLMResult, output: str, latency_ms: int) -> None:
    with session_scope() as s:
        s.add(
            AgentRun(
                thread_id=thread_id, agent=agent, model=f"{res.provider}:{res.model}", input=prompt[:4000], output=output[:4000],
                input_tokens=res.input_tokens, output_tokens=res.output_tokens, cost_usd=res.cost_usd, latency_ms=latency_ms,
            )
        )


def thread_cost(thread_id: str) -> float:
    with session_scope() as s:
        return float(sum(r.cost_usd for r in s.query(AgentRun).filter(AgentRun.thread_id == thread_id).all()))
