import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="orch_test_")
os.environ.update(
    DATABASE_URL=f"sqlite:///{_tmp}/app.db",
    CHECKPOINT_DB=f"{_tmp}/ckpt.db",
    CHROMA_PATH=f"{_tmp}/chroma",
    VECTOR_BACKEND="local",
    SYNC_EXECUTION="1",
    REDIS_URL="",
    ANTHROPIC_API_KEY="",
    OPENAI_API_KEY="",
    SUPERVISOR_PROVIDER="fake",
    AGENT_PROVIDER="fake",
    CHEAP_PROVIDER="fake",
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.api.main import app  # noqa: E402
from app.db.session import init_db  # noqa: E402


@pytest.fixture(scope="session")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def chat(client, email: str, text: str, thread_id: str | None = None) -> tuple[str, dict]:
    if not thread_id:
        thread_id = client.post("/threads", json={"email": email}).json()["thread_id"]
    r = client.post(f"/threads/{thread_id}/messages", json={"content": text})
    assert r.status_code == 202, r.text
    return thread_id, client.get(f"/threads/{thread_id}").json()
