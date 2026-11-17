import sys
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from src.tools import KnowledgeRAGService

load_dotenv()


mcp = MCPServer(
    name="Indian-Knowledge-RAG",
    instructions = (
        "Provides verified, citation-backed answers on Indian Polity, Governance," \
        "and Current Affairs from indexed SPM Monthly Magazine"
    ),
)

@mcp.tool()
def lookup_historical_data(query: str, top_k: int = 5) -> str:
    """
    Search the indexed Indian Polity & Governance knowledge base using hybrid
    retrievel (ChromaDB + BM25 + FlashRank reranking) and return a grounded JSON
    answer with verbatim quotes and chunk citations.
    """
    generator = KnowledgeRAGService.get_instance()
    grounded_answer = generator.answer_query(query, top_k=top_k)
    
    return grounded_answer.model_dump_json(indent=2)

@mcp.resource("knowledge://stats")
def get_index_stats() -> str:
    """Returns the number of indexed chunks currently stored in ChromaDB and BM25."""
    generator = KnowledgeRAGService.get_instance()
    dense_count = generator.retriever.dense_store.collection.count()
    sparse_count = len(generator.retriever.bm25_index.corpus_chunks)
    return f"Indexed chunks - ChormaDB: {dense_count}, BM25: {sparse_count}"

if __name__ == "__main__":
    mcp.run(transport="stdio")