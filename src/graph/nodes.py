import os
import re
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from src.graph.state import AgentState
from src.tools import KnowledgeRAGService
from src.generator import GroundedAnswer

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key for gemini not found in env file")

llm = ChatGoogleGenerativeAI(
    model= "gemini-3.5-flash-lite",
    google_api_key=api_key,
)

generator = KnowledgeRAGService.get_instance()

def contextualize_query_node(state: AgentState) -> dict:
    """
    Rewrites the user's query using chat history so it stands alone.
    """
    print("context")
    if not state.get("chat_history"):
        return {"contextualized_query": state["query"], "retry_count": 0}
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the user's question into a standalone search query using the chat history. "
            "Output ONLY the rewritten query text, with no explanation or formatting.",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
    ])
    res = (prompt | llm).invoke(
        {"chat_history": state["chat_history"], "query": state["query"]}
    )
    

    return {"contextualized_query": res.text.strip(), "retry_count": 0}


def retrieve_and_generate_node(state: AgentState) -> dict:
    """
    Retrieves documents and generates a draft answer.
    """
    query = state["contextualized_query"]
    docs = generator.retriever.retrieve(query, final_top_k=5)
    if not docs:
        return{
            "documents": [],
            "draft_answer": "No relevant document sections were found matching your query."
        }
    context = generator._format_context(retrieved_chunks=docs)
    grounded: GroundedAnswer = (generator.prompt | generator.structured_llm).invoke({
        "query": query,
        "context": context
    })

    return {
        "documents": docs,
        "draft_answer": grounded.answer,
        "citations": [c.model_dump() for c in grounded.citations],
        "has_sufficient_context": grounded.has_sufficient_context,
    }

def _normalize_text(text: str) -> str:
    """Collapses extra whitespace and lowercases text for reliable substring matching"""
    return re.sub(r"[\W_]+", "", text).lower()

def verify_citations_node(state: AgentState) -> dict: 
    """
    Verifies the authenticity of a citation using the retrieved documents.
    """
    docs = state.get("documents", [])
    citations = state.get("citations", [])
    has_sufficient_context = state.get("has_sufficient_context", False)
    if not docs or not has_sufficient_context or not citations:
        return {"is_verified": False}

    chunk_map = {
        d["chunk_id"]: _normalize_text(d.get("content", "")) for d in docs
    }

    for citation in citations:
        chunk_id = citation.get("chunk_id")
        quote = _normalize_text(citation.get("verbatim_quote", ""))

        if not chunk_id or chunk_id not in chunk_map:
            return {"is_verified": False}

        if not quote or quote not in chunk_map[chunk_id]:
            return {"is_verified": False}
    print("verified")
    return {"is_verified": True}


def reformulate_query_node(state: AgentState) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite this search query with better keywords to improve document retrieval. "
            "Output ONLY the rewritten query text, with no explanation or formatting.",
        ),
        ("human", "{query}"),
    ])
    better_query = (prompt | llm).invoke({"query": state["contextualized_query"]})
    return {
        "contextualized_query": better_query.text.strip(),  # <-- Must be .text.strip(), not .content
        "retry_count": state.get("retry_count", 0) + 1,
    }
    
def format_final_response_node(state: AgentState) -> dict:
    """
    Formats the final response to include the answer and its citations.
    """
    sources = []
    seen_sources = set()
    for i, d in enumerate(state.get("documents", []), start=1):
        meta = d.get("metadata", {})
        section = meta.get("section", "General")
        page_num = meta.get("page_number")
        doc_name = meta.get("doc_name", "Unknown")
        
        source_key = (doc_name, section, page_num)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)

        page_str = f", Page {page_num}" if page_num is not None else ""
        sources.append(f"[{len(sources) + 1}] {doc_name} (Section: {section}{page_str})")

    sources_str = "\n".join(sources)
    final_text = f"{state['draft_answer']}\n\n**Sources:**\n{sources_str}"

    history = list(state.get("chat_history") or [])
    history.append(("human", state["query"]))
    history.append(("ai", state["draft_answer"]))
    return {"final_response": final_text, "chat_history": history}

def route_after_verification(state: AgentState) -> Literal["format_final_response", "reformulate_query"]:
    if state["is_verified"] or state.get("retry_count", 0) >= 2:
        return "format_final_response"
    return "reformulate_query"


