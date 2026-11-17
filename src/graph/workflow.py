from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
from src.graph.state import AgentState
from src.graph.nodes import (
    contextualize_query_node,
    retrieve_and_generate_node,
    verify_citations_node,
    reformulate_query_node,
    format_final_response_node,
    route_after_verification,
)

def _create_state_graph(db_path: str = "data/checkpoints.db"):
    graph = StateGraph(AgentState)

    nodes = {
        "contextualize": contextualize_query_node,
        "retrieve_generate": retrieve_and_generate_node,
        "verify": verify_citations_node,
        "reformulate_query": reformulate_query_node,
        "format_final_response": format_final_response_node
    }

    for name, func in nodes.items():
        graph.add_node(name, func)


    edges = [
        (START, "contextualize"),
        ("contextualize", "retrieve_generate"),
        ("retrieve_generate", "verify"),
        ("reformulate_query", "retrieve_generate"),
        ("format_final_response", END),
    ]

    for start_node, end_node in edges:
        graph.add_edge(start_node, end_node)

    graph.add_conditional_edges("verify", route_after_verification)
    return graph


def build_workflow(db_path: str = "data/checkpoints.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    memory = SqliteSaver(conn=conn)
    return _create_state_graph().compile(checkpointer=memory)


def build_async_workflow(async_checkpointer):
    return _create_state_graph().compile(checkpointer=async_checkpointer)

app = build_workflow()