"""Vector store abstraction: ChromaDB (preferred) with a SQL-backed local fallback.

Embeddings are a deterministic hashing embedder so the project runs offline with no model
download. Swap `embed()` for OpenAI embeddings in production if you want better recall.
"""
import hashlib
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import get_settings
from app.db.models import LocalVector
from app.db.session import session_scope

DIM = 384
_TOKEN = re.compile(r"[a-z0-9$]+")
_STOP = {"the", "a", "an", "is", "to", "of", "and", "in", "on", "for", "i", "my", "it", "was", "with", "be", "me"}


_ALIASES = {"login": "log", "logging": "log", "crashes": "crash", "crashed": "crash", "crashing": "crash", "cant": "cannot", "t": ""}


def _stem(w: str) -> str:
    w = _ALIASES.get(w, w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    toks = [t for t in (_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP) if t]
    grams = [(t, 1.0) for t in toks] + [(f"{a}_{b}", 0.5) for a, b in zip(toks, toks[1:])]
    for g, w in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        vec[h % DIM] += w
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Hit:
    id: str
    text: str
    score: float
    meta: dict


class LocalStore:
    name = "local"

    def upsert(self, collection: str, id: str, text: str, meta: dict) -> None:
        with session_scope() as s:
            row = s.get(LocalVector, id)
            if row:
                row.text, row.meta, row.embedding = text, meta, embed(text)
            else:
                s.add(LocalVector(id=id, collection=collection, text=text, meta=meta, embedding=embed(text)))

    def query(self, collection: str, text: str, k: int = 4, where: dict | None = None) -> list[Hit]:
        q = embed(text)
        with session_scope() as s:
            rows = s.query(LocalVector).filter(LocalVector.collection == collection).all()
            hits = [
                Hit(r.id, r.text, cosine(q, r.embedding), r.meta)
                for r in rows
                if all(r.meta.get(key) == v for key, v in (where or {}).items())
            ]
        return sorted(hits, key=lambda h: -h.score)[:k]

    def delete(self, collection: str, ids: list[str]) -> None:
        with session_scope() as s:
            s.query(LocalVector).filter(LocalVector.id.in_(ids)).delete(synchronize_session=False)


class ChromaStore:
    name = "chroma"

    def __init__(self) -> None:
        import chromadb

        s = get_settings()
        if s.chroma_host:
            self.client = chromadb.HttpClient(host=s.chroma_host, port=s.chroma_port)
        else:
            self.client = chromadb.PersistentClient(path=s.chroma_path)
        self.client.heartbeat()

    def _col(self, name: str):
        return self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def upsert(self, collection: str, id: str, text: str, meta: dict) -> None:
        self._col(collection).upsert(ids=[id], documents=[text], embeddings=[embed(text)], metadatas=[meta or {"_": 1}])

    def query(self, collection: str, text: str, k: int = 4, where: dict | None = None) -> list[Hit]:
        col = self._col(collection)
        if col.count() == 0:
            return []
        kwargs = {"where": where} if where else {}
        if where and len(where) > 1:
            kwargs = {"where": {"$and": [{k_: v} for k_, v in where.items()]}}
        r = col.query(query_embeddings=[embed(text)], n_results=min(k, col.count()), **kwargs)
        return [
            Hit(i, d, 1 - dist, m or {})
            for i, d, dist, m in zip(r["ids"][0], r["documents"][0], r["distances"][0], r["metadatas"][0])
        ]

    def delete(self, collection: str, ids: list[str]) -> None:
        if ids:
            self._col(collection).delete(ids=ids)


@lru_cache
def get_store():
    backend = get_settings().vector_backend
    if backend in ("auto", "chroma"):
        try:
            return ChromaStore()
        except Exception:
            if backend == "chroma":
                raise
    return LocalStore()
