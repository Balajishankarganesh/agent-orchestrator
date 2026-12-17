from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # conversation (persisted by the checkpointer)
    thread_id: str
    user_id: int
    email: str
    # ---- per-turn fields, reset by retrieve_memory ----
    memories: list[str]
    next: str
    done: list[str]  # specialists that finished this turn
    outputs: dict[str, str]  # specialist -> its answer
    steps: int
    flagged: bool  # possible prompt injection
    escalate_reason: str
    pending: dict[str, Any] | None  # sensitive tool call awaiting human approval
    final: str
