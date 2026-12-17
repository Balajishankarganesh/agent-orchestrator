import pytest

chromadb = pytest.importorskip("chromadb")


def test_chroma_roundtrip(tmp_path, monkeypatch):
    from app.core.config import get_settings
    from app.memory.store import ChromaStore

    monkeypatch.setattr(get_settings(), "chroma_path", str(tmp_path))
    st = ChromaStore()
    st.upsert("test_col", "a", "customer prefers email contact", {"user_id": 1})
    st.upsert("test_col", "b", "app crashes on launch", {"user_id": 1})
    st.upsert("test_col", "c", "customer prefers email contact", {"user_id": 2})
    hits = st.query("test_col", "email preference", 2, {"user_id": 1})
    assert hits[0].id == "a" and all(h.meta["user_id"] == 1 for h in hits)
