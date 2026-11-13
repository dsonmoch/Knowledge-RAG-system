import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph
from src.graph.state import AgentState
from src.hybrid_search import HybridRetriever
from src.vector_store import VectorStore
from src.bm25_index import BM25SearchIndex

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key for gemini not found in env file")

llm = ChatGoogleGenerativeAI(
    model= "gemini-3.5-flash-lite",
    google_api_key=api_key,
)

vector_store = VectorStore(persists_dir="data/chroma_db")
bm25_index = BM25SearchIndex(index_path="data/bm25_index.pkl")

def contextualize_query_node(state: AgentState) -> dict:
    """
    Rewrites the user's query using chat history so it stands alone.
    """
    print("-"*10)
    print("Contextualizing")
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
    print(state["chat_history"])
    res = (prompt | llm).invoke(
        {"chat_history": state["chat_history"], "query": state["query"]}
    )
    

    return {"contextualized_query": res.text.strip(), "retry_count": 0}

def format_context(retrieved_chunks: list[Document]) -> str:
    """
    Formats the retrieved chunks into a string for the LLM.
    """
    print("-"*10)
    print("Formatting Context")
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
    print("-"*10)
    print("Retrieveing and Generating")
    query = state["contextualized_query"]
    print(query)
    retriever = HybridRetriever(vector_store, bm25_index)
    docs = retriever.retrieve(query)
    context_str = format_context(docs)
    print('-'*50)
    print(context_str)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the question using ONLY the context below. Cite sources "
            "inline as [1], [2].\n\nContext:\n{context}",
        ),
        ("human", "{query}"),
    ])

    draft = (prompt | llm).invoke({"context": context_str, "query": query})

    return {
        "documents": docs,
        "draft_answer": draft.text,
    }

class VerificationResult(BaseModel):
    is_supported: bool = Field(
        description=(
            "True if all claims and citations are grounded in the documents."
        )
    )



def verify_citations_node(state: AgentState) -> dict:  # <-- Changed type hint from bool to dict
    """
    Verifies the authenticity of a citation using the retrieved documents.
    """
    print("-"*10)
    print("Verifying citations")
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
    print("-"*10)
    print("Reformulating query")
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
    print("-"*10)
    print("Formatting final response")
    sources = []
    for i, d in enumerate(state.get("documents", []), start=1):
        meta = d.get("metadata", {})
        doc_name = meta.get("doc_name", "Unknown")
        page = meta.get("page", "?")
        sources.append(f"[{i}] {doc_name} (Page {page})")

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



if __name__ == "__main__":
    
    vector_store = VectorStore(persists_dir="data/chroma_db")
    bm25_index = BM25SearchIndex(index_path="data/bm25_index.pkl")
    retriever = HybridRetriever(vector_store, bm25_index)
    response = retriever.retrieve("What are the key clauses in the October Magazine 2026 PDF?")
    print("Retrieved Documents:")
    for doc in response:
        print(f"- {doc.get('metadata', {})}")