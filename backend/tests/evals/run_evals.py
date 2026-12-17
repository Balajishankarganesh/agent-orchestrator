"""Evaluation harness: routing accuracy, escalation precision/recall.

Run offline (fake LLM):      python -m tests.evals.run_evals
Run against real models:     set ANTHROPIC_API_KEY / OPENAI_API_KEY and unset *_PROVIDER=fake.
Refund approvals are never executed here: the harness stops at the first interrupt.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

CASES = Path(__file__).with_name("cases.jsonl")


def setup_env():
    tmp = tempfile.mkdtemp(prefix="orch_eval_")
    os.environ.update(DATABASE_URL=f"sqlite:///{tmp}/a.db", CHECKPOINT_DB=f"{tmp}/c.db", CHROMA_PATH=f"{tmp}/ch",
                      SYNC_EXECUTION="1", REDIS_URL="")
    os.environ.setdefault("VECTOR_BACKEND", "local")
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        for k in ("SUPERVISOR_PROVIDER", "AGENT_PROVIDER", "CHEAP_PROVIDER"):
            os.environ[k] = "fake"


def run() -> dict:
    setup_env()
    from fastapi.testclient import TestClient

    from app.api.main import app
    from app.db.session import init_db

    init_db()
    ok_route = tp = fp = fn = 0
    failures = []
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    with TestClient(app) as c:
        for case in cases:
            tid = c.post("/threads", json={"email": case["email"]}).json()["thread_id"]
            c.post(f"/threads/{tid}/messages", json={"content": case["query"]})
            ev = c.get(f"/threads/{tid}/events").json()
            route = [e["payload"]["next"] for e in ev if e["type"] == "supervisor" and e["payload"]["next"] != "FINISH"]
            escalated = "human" in route
            if route == case["expected_route"]:
                ok_route += 1
            else:
                failures.append((case["query"], case["expected_route"], route))
            tp += escalated and case["expect_escalation"]
            fp += escalated and not case["expect_escalation"]
            fn += (not escalated) and case["expect_escalation"]
    n = len(cases)
    return {
        "cases": n, "routing_accuracy": round(ok_route / n, 3),
        "escalation_precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "escalation_recall": round(tp / (tp + fn), 3) if tp + fn else 1.0, "failures": failures,
    }


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    r = run()
    print(json.dumps(r, indent=2))
    sys.exit(0 if r["routing_accuracy"] >= 0.9 else 1)
