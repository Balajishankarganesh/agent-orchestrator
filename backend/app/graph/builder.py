import sqlite3
from functools import lru_cache

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.graph import nodes
from app.graph.schemas import AGENTS
from app.graph.state import State


def build_graph(checkpointer):
    g = StateGraph(State)
    g.add_node("retrieve_memory", nodes.retrieve_memory)
    g.add_node("supervisor", nodes.supervisor)
    for a in AGENTS:
        g.add_node(a, nodes.make_agent_node(a))
    g.add_node("approval_gate", nodes.approval_gate)
    g.add_node("human", nodes.human_node)
    g.add_node("responder", nodes.responder)
    g.add_node("memory_write", nodes.memory_write)

    g.add_edge(START, "retrieve_memory")
    g.add_edge("retrieve_memory", "supervisor")
    g.add_conditional_edges(
        "supervisor", nodes.route_from_supervisor, {**{a: a for a in AGENTS}, "human": "human", "FINISH": "responder"}
    )
    for a in AGENTS:
        g.add_conditional_edges(a, nodes.after_agent, {"approval_gate": "approval_gate", "supervisor": "supervisor"})
    g.add_edge("approval_gate", "supervisor")
    g.add_edge("human", "responder")
    g.add_edge("responder", "memory_write")
    g.add_edge("memory_write", END)
    return g.compile(checkpointer=checkpointer)


def make_checkpointer():
    """Postgres in docker (survives restarts, shared by workers); SQLite file locally."""
    s = get_settings()
    if s.database_url.startswith("postgres"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            s.database_url.replace("+psycopg", ""), max_size=10, kwargs={"autocommit": True, "prepare_threshold": 0}
        )
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    conn = sqlite3.connect(s.checkpoint_db, check_same_thread=False, timeout=30)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


@lru_cache
def get_graph():
    return build_graph(make_checkpointer())
