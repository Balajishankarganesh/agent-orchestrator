"""Long-term semantic memory: retrieval, writing (with dedupe + TTL + importance) and cleanup."""
import logging
import uuid
from datetime import timedelta

from app.core.config import get_settings
from app.db.models import MemoryMeta, now
from app.db.session import session_scope
from app.memory.store import get_store

log = logging.getLogger(__name__)
COLLECTION = "customer_memories"


def rebuild_index() -> int:
    """Re-create the vector index from Postgres/SQL (the source of truth). Used to self-heal after
    an unclean shutdown of an embedded vector store."""
    store = get_store()
    with session_scope() as db:
        rows = [(m.vector_id, m.text, m.user_id, m.importance) for m in db.query(MemoryMeta).all()]
    if hasattr(store, "client"):
        try:
            store.client.delete_collection(COLLECTION)
        except Exception:  # noqa: BLE001
            pass
    for vid, text, uid, imp in rows:
        store.upsert(COLLECTION, vid, text, {"user_id": uid, "importance": imp})
    return len(rows)


def _query(text: str, k: int, user_id: int):
    try:
        return get_store().query(COLLECTION, text, k, {"user_id": user_id})
    except Exception:  # noqa: BLE001
        log.warning("vector query failed; rebuilding memory index from SQL")
        try:
            rebuild_index()
            return get_store().query(COLLECTION, text, k, {"user_id": user_id})
        except Exception:  # noqa: BLE001
            log.exception("memory index unavailable")
            return []


def retrieve(user_id: int, query: str, k: int | None = None) -> list[str]:
    s = get_settings()
    hits = _query(query, k or s.memory_top_k, user_id)
    with session_scope() as db:
        alive = {
            m.vector_id
            for m in db.query(MemoryMeta).filter(MemoryMeta.user_id == user_id).all()
            if m.expires_at is None or m.expires_at > now()
        }
    return [h.text for h in hits if h.id in alive and h.score > 0.05]


def ttl_days(importance: float) -> int | None:
    if importance >= 0.8:
        return None  # keep forever (preferences, key facts)
    return 365 if importance >= 0.6 else 90 if importance >= 0.4 else 30


def write(user_id: int, thread_id: str, facts: list[tuple[str, float]]) -> list[str]:
    """Store facts; skip near-duplicates (refresh importance/TTL on the existing memory instead)."""
    s = get_settings()
    store = get_store()
    written: list[str] = []
    for text, importance in facts:
        text = text.strip()
        if not text:
            continue
        near = _query(text, 1, user_id)
        if near and near[0].score >= s.memory_dedupe_similarity:
            with session_scope() as db:
                m = db.query(MemoryMeta).filter_by(vector_id=near[0].id).first()
                if m and importance > m.importance:
                    m.importance = importance
                    d = ttl_days(importance)
                    m.expires_at = now() + timedelta(days=d) if d else None
            continue
        vid = uuid.uuid4().hex
        d = ttl_days(importance)
        store.upsert(COLLECTION, vid, text, {"user_id": user_id, "importance": importance})
        with session_scope() as db:
            db.add(
                MemoryMeta(
                    user_id=user_id, vector_id=vid, text=text, importance=importance,
                    source_thread=thread_id, expires_at=now() + timedelta(days=d) if d else None,
                )
            )
        written.append(text)
    return written


def cleanup_expired() -> int:
    with session_scope() as db:
        old = db.query(MemoryMeta).filter(MemoryMeta.expires_at != None, MemoryMeta.expires_at < now()).all()  # noqa: E711
        ids = [m.vector_id for m in old]
        for m in old:
            db.delete(m)
    if ids:
        get_store().delete(COLLECTION, ids)
    return len(ids)


def list_memories(user_id: int) -> list[dict]:
    with session_scope() as db:
        rows = db.query(MemoryMeta).filter(MemoryMeta.user_id == user_id).order_by(MemoryMeta.created_at.desc()).all()
        return [
            {"text": m.text, "importance": m.importance, "created_at": m.created_at.isoformat(),
             "expires_at": m.expires_at.isoformat() if m.expires_at else None, "thread": m.source_thread}
            for m in rows
        ]
