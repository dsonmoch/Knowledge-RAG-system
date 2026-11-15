import os
import json
from langchain_core.tools import tool
from src.ingest import load_and_chunk_pdf
from src.vector_store import VectorStore as DenseVectorStore
from src.bm25_index import BM25SearchIndex 
from src.hybrid_search import HybridRetriever
from src.generator import GroundedGenerator

class KnowledgeRAGService:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            dense_store = DenseVectorStore()
            sparse_index = BM25SearchIndex()
            if dense_store.collection.count() == 0 or not os.path.exists(sparse_index.index_path):
                pdf_path = os.path.join("data","raw_file","October Magazine 2026.pdf")
                chunks = load_and_chunk_pdf(pdf_path)
                dense_store.add_chunks(chunks)
                sparse_index.build_and_save(chunks)
            else:
                sparse_index.load()

            retriever = HybridRetriever(dense_store, sparse_index)
            generator = GroundedGenerator(retriever)
            cls._instance = generator

        return cls._instance

    @tool
    @staticmethod
    def lookup_historical_data(query: str) -> str:
        """Queries exact historical details of Modern India
        Always returns verified citations with exact quotes """

        generator = KnowledgeRAGService.get_instance()
        grounded_answer = generator.answer_query(query)
        return grounded_answer.model_dump_json(indent=2)


