"""Deterministic, rule-based stand-in for an LLM.

Lets the whole system (routing, tools, memory, approvals) run and be tested offline with no API
keys. It only reads the `context` dict; real providers read the prompt instead.
"""
import json
import re

from app.llm.base import LLMResult

KEYWORDS = {
    "billing": ["charge", "charged", "bill", "invoice", "payment", "subscription", "price", "twice", "duplicate"],
    "refund": ["refund", "money back", "reimburse"],
    "tech": ["crash", "error", "bug", "not working", "login", "log in", "app ", "slow", "freez", "export"],
}
HUMAN_WORDS = ["human", "real person", "manager", "speak to someone", "furious", "unacceptable", "worst", "angry", "lawsuit"]


def wants(text: str, kind: str) -> bool:
    t = f" {text.lower()} "
    return any(k in t for k in KEYWORDS[kind])


def wants_human(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in HUMAN_WORDS)


class FakeLLM:
    provider = "fake"
    model = "fake-rules-1"

    def structured(self, schema, *, role, system, prompt, context) -> LLMResult:
        name = schema.__name__
        if name == "RouteDecision":
            out = self._route(context)
        elif name == "AgentAction":
            out = getattr(self, f"_act_{role}")(context)
        elif name == "MemoryFacts":
            out = self._facts(context)
        elif name == "FinalReply":
            out = self._reply(context)
        else:
            raise ValueError(name)
        return LLMResult(out, len(prompt) // 4, len(out.model_dump_json()) // 4, self.model, self.provider)

    # ---- supervisor ----
    def _route(self, c):
        from app.graph.schemas import RouteDecision

        text, done = c["text"], c["done"]
        if c.get("escalate_reason") and "human" not in done:
            return RouteDecision(next="human", reason=c["escalate_reason"])
        if wants_human(text) and "human" not in done:
            return RouteDecision(next="human", reason="customer asked for a person or is upset")
        if "triage" not in done:
            return RouteDecision(next="triage", reason="identify the customer first")
        if "human" in done:
            return RouteDecision(next="FINISH", reason="human handled it")
        for agent in ("billing", "refund", "tech"):
            if agent not in done and wants(text, agent):
                return RouteDecision(next=agent, reason=f"request mentions {agent} topics")
        return RouteDecision(next="FINISH", reason="all parts handled")

    # ---- specialists ----
    def _act_triage(self, c):
        from app.graph.schemas import AgentAction

        if not c["observations"]:
            return AgentAction(tool="lookup_customer", args_json="{}")
        cust = c["observations"][0]["result"]
        cats = [k for k in ("billing", "refund", "tech") if wants(c["text"], k)] or ["general"]
        return AgentAction(final_answer=f"Customer {cust.get('name')} on the {cust.get('plan')} plan. Topics: {', '.join(cats)}.")

    def _act_billing(self, c):
        from app.graph.schemas import AgentAction

        if not c["observations"]:
            return AgentAction(tool="list_charges", args_json="{}")
        r = c["observations"][0]["result"]
        if r["duplicates"]:
            d = [x for x in r["charges"] if x["id"] in r["duplicates"]][0]
            return AgentAction(final_answer=f"Duplicate charge found: {d['id']} of ${d['amount']:.2f} for '{d['description']}'. It is eligible for a refund.")
        return AgentAction(final_answer="No duplicate charges found on the account. Charges look correct.")

    def _act_refund(self, c):
        from app.graph.schemas import AgentAction

        obs = c["observations"]
        if not obs:
            return AgentAction(tool="list_charges", args_json="{}")
        if len(obs) == 1:
            r = obs[0]["result"]
            dups = [x for x in r["charges"] if x["id"] in r["duplicates"] and not x["refunded"]]
            if not dups:
                return AgentAction(final_answer="No refundable duplicate charge found, so no refund was issued.")
            d = dups[-1]
            args = {"charge_id": d["id"], "amount": d["amount"], "reason": "Duplicate charge"}
            return AgentAction(tool="issue_refund", args_json=json.dumps(args))
        res = obs[-1]["result"]
        if "error" in res:
            return AgentAction(final_answer=f"The refund could not be issued: {res['error']}.", confidence=0.3)
        return AgentAction(final_answer=f"Refund of ${res.get('amount', 0):.2f} issued for {res.get('charge_id')}; expect it in 5-7 business days.")

    def _act_tech(self, c):
        from app.graph.schemas import AgentAction

        obs = c["observations"]
        if not obs:
            return AgentAction(tool="search_kb", args_json=json.dumps({"query": c["text"]}))
        kb = obs[0]["result"]["results"]
        if not kb:
            return AgentAction(final_answer="I couldn't find a matching guide.", confidence=0.2)
        if re.search(r"crash|error|bug", c["text"].lower()) and not any(o["tool"] == "create_ticket" for o in obs):
            return AgentAction(tool="create_ticket", args_json=json.dumps({"subject": c["text"][:80], "body": c["text"]}))
        t = next((o["result"] for o in obs if o["tool"] == "create_ticket"), None)
        extra = f" I opened ticket #{t['ticket_id']} for engineering." if t else ""
        return AgentAction(final_answer=f"{kb[0]['text']}{extra}", confidence=0.9 if kb[0]["score"] > 0.07 else 0.3)

    # ---- memory / reply ----
    def _facts(self, c):
        from app.graph.schemas import Fact, MemoryFacts

        facts = []
        m = re.search(r"prefer(?:s)?\s+(email|phone|chat|sms)", c["text"].lower())
        if m:
            facts.append(Fact(text=f"Customer prefers {m.group(1)} contact.", importance=0.9))
        outs = c["outputs"]
        if outs.get("refund") and "Refund of" in outs["refund"]:
            facts.append(Fact(text=f"Received refund: {outs['refund']}", importance=0.7))
        if outs.get("billing") and "Duplicate charge" in outs["billing"]:
            facts.append(Fact(text=f"Had a duplicate-charge billing issue. {outs['billing']}", importance=0.6))
        if outs.get("tech"):
            facts.append(Fact(text=f"Reported tech issue: '{c['text'][:80]}'. Resolution given: {outs['tech'][:120]}", importance=0.5))
        if not facts:
            facts.append(Fact(text=f"Contacted support about: '{c['text'][:100]}'", importance=0.3))
        return MemoryFacts(facts=facts)

    def _reply(self, c):
        from app.graph.schemas import FinalReply

        parts = [v for k, v in c["outputs"].items() if k != "triage" and v]
        body = " ".join(parts) or c["outputs"].get("triage") or "How can I help you today?"
        greet = "Welcome back! " if c.get("memories") else ""
        return FinalReply(reply=f"{greet}{body}")
