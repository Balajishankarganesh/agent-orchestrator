from typing import Literal

from pydantic import BaseModel, Field

AGENTS = ["triage", "billing", "tech", "refund"]
Route = Literal["triage", "billing", "tech", "refund", "human", "FINISH"]


class RouteDecision(BaseModel):
    """Supervisor output: which node runs next."""

    next: Route = Field(description="Next specialist to run, 'human' to escalate, or 'FINISH' when every part of the request is handled")
    reason: str = Field(description="One short sentence explaining the choice")


class AgentAction(BaseModel):
    """Either call one tool (tool + args_json) or give the final answer (final_answer)."""

    tool: str | None = Field(default=None, description="Tool name to call, or null when answering")
    args_json: str = Field(default="{}", description="JSON object with the tool arguments")
    final_answer: str | None = Field(default=None, description="Final answer for this specialist's part of the request")
    confidence: float = Field(default=0.8, description="0..1 confidence in the final answer")


class Fact(BaseModel):
    text: str
    importance: float = Field(description="0..1; preferences and key account facts >= 0.8, routine resolutions ~0.5")


class MemoryFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


class FinalReply(BaseModel):
    reply: str
