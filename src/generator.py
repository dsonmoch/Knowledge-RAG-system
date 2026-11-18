import os
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.bm25_index import BM25SearchIndex
from src.hybrid_search import HybridRetriever
from src.vector_store import VectorStore

load_dotenv()

class Citation(BaseModel):
    chunk_id: str = Field(
        description="The exact chunk_id from which this fact was extracterd."
    )
    page_number: int = Field(
        description="The page number in the source document where this fact was found."
    )
    verbatim_quote: str = Field(
        description="An exact word-for-word quote from the chunk supporting the answer."
    )

class GroundedAnswer(BaseModel):
    has_sufficient_context: bool = Field(
        description="Set the True if the retrived context contains the commplete answer, False if information is missing or unclear."
    )
    answer: str = Field(
        description="The clear, professional answer to the query. If has_sufficient_context if False, state clearly what information is missing."
    )
    citations: List[Citation] = Field(
        description="List of verifiable citations backing every material claim in the answer."
    )
    unresolved_questions: List[str] = Field(
        default_factory=list,
        description="Any parts fo the question that could not be answered using the provided context."
    )


class GroundedGenerator:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("API key for gemini not found in env file")

        self.llm = ChatGoogleGenerativeAI(
            model= "gemini-3.5-flash-lite",
            google_api_key=api_key,
        )

        self.structured_llm = self.llm.with_structured_output(GroundedAnswer)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are History Expert, a strict, zero-hallucination fact verifier and study assistant.

            Your task is to answer user queries using ONLY the provided verified context chunks below.

            STRICT GROUNDING RULES:
            1. Every factual statement must be directly attributable to a provided chunk.
            2. In the citations list, provide the exact `chunk_id`, `page_number`, and a `verbatim_quote` copied directly from the text.
            3. If the provided context DOES NOT contain enough evidence to answer the question with 100 percent certainty, set `has_sufficient_context` to False, explain what is missing, and leave citations empty or list only partial evidence.
            4. NEVER assume, extrapolate, or use external knowledge not explicitly stated in the context chunks."""),
            ("human", """User Query:{query} 
            Verified Retrieved Context Chunks: {context}
            Provide your grounded analysis according to the schema.""")
        ])

    @staticmethod
    def _format_context(retrieved_chunks: List[dict]) -> str:
        """Format retrieved chunk with clear seperation and medtadata labels."""
        formatted_block = []

        for c in retrieved_chunks:
            meta = c.get("metadata", {})
            block = (
                f"---START CHUNK [{c['chunk_id']}] ---\n"
                f"Document: {meta.get('doc_name', 'Unknown')}\n"
                f"Relevance Score: {c.get('relevance_score', 0.0)}\n"
                f"Section: {meta.get('section', 'Unknown')}\n"
                f"Page: {meta.get('page_number', 'Unknown')}\n"
                f"Content: {c.get('content', '')}\n"
                f"---END CHUNK [{c['chunk_id']}] ---\n"
            )
            formatted_block.append(block)
        return "\n\n".join(formatted_block)

    def answer_query(self, query: str, top_k: int = 5) -> GroundedAnswer:
        """Retrieves context and generates a grounded answer to the query."""
        retrieved_chunks = self.retriever.retrieve(query, final_top_k= top_k)
        
        if not retrieved_chunks:
            return GroundedAnswer(
                has_sufficient_context= False,
                answer="No relevant contract clauses or document sections were found matching your query.",
                citations=[],
                unresolved_questions=[]
            )

        formatted_context = self._format_context(retrieved_chunks)

        chain = self.prompt | self.structured_llm
        result: GroundedAnswer = chain.invoke({
            "query": query,
            "context": formatted_context
        })

        return result

def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    dense_store = VectorStore(persists_dir=str(data_dir / "chroma_db"))
    bm25_index = BM25SearchIndex(index_path=str(data_dir / "bm25_index.pkl"))
    bm25_index.load()

    retriever = HybridRetriever(dense_store, bm25_index)
    generator = GroundedGenerator(retriever)

    query = input("Ask a question: ").strip()
    if not query:
        raise ValueError("A non-empty question is required.")

    answer = generator.answer_query(query)
    print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
