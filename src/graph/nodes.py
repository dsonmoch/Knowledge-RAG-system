import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph
from src.graph.state import AgentState
from src.tools import KnowledgeRAGService
from src.vector_store import VectorStore
from src.bm25_index import BM25SearchIndex
from src.generator import GroundedAnswer,  GroundedGenerator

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

def format_context(retrieved_chunks: list[Document]) -> str:
    """
    Formats the retrieved chunks into a string for the LLM.
    """
    context = []
    for i, c in enumerate(retrieved_chunks, start=1):
        meta = c.get("metadata", {})
        block = (
            f"---START CHUNK [{i}] ---\n"
            f"Document: {meta.get('doc_name', 'Unknown')} (Page {meta.get('page', '?')})\n"
            f"Chunk ID: {c.get('chunk_id', 'Unknown')}\n"
            f"Relevance Score: {c.get('relevance_score', 0.0):.4f}\n"
            f"Content: {c.get('content', '')}\n"
            f"---END CHUNK [{i}] ---"
        )
        context.append(block)
    return "\n\n".join(context)

def retrieve_and_generate_node(state: AgentState) -> dict:
    """
    Retrieves documents and generates a draft answer.
    """
    query = state["contextualized_query"]
    document = state.get("documents", [])
    where = {"doc_name": d["metadata"]["doc_name"] for d in document}

    docs = generator.retriever.retrieve(query,where=where, final_top_k=5)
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

class VerificationResult(BaseModel):
    is_supported: bool = Field(
        description=(
            "True if all claims and citations are grounded in the documents."
        )
    )



def verify_citations_node(state: AgentState) -> dict: 
    """
    Verifies the authenticity of a citation using the retrieved documents.
    """
    docs = state.get("documents", [])
    if not docs:
        return {"is_verified": False}

    docs_text = "\n\n".join(
        f"[{i+1}] {d['content']}" for i, d in enumerate(docs)
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Check if the draft answer is 100 percent supported by the documents and cited accurately.",
        ),
        ("human", "Documents:\n{docs}\n\nDraft Answer:\n{draft}"),
    ])

    grader = prompt | llm.with_structured_output(VerificationResult)
    result = grader.invoke({"docs": docs_text, "draft": state["draft_answer"]})
    return {"is_verified": result.is_supported}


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
    filtered_doc_name = []
    for i, d in enumerate(state.get("documents", []), start=1):
        meta = d.get("metadata", {})
        doc_name = meta.get("doc_name", "Unknown")
        if doc_name in filtered_doc_name:
            continue
        filtered_doc_name.append(doc_name)
        sources.append(f"[{i}] {doc_name}")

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


