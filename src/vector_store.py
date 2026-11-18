import os
import sys
from pathlib import Path
from typing import List
import time
import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.ingest import DocumentChunk, load_and_chunk_pdf

load_dotenv()

class VectorStore:
    def __init__(self, persists_dir: str = "data/chroma_db", collection_name: str = "knowledge_rag_system"):
        self.persists_dir = persists_dir
        self.collection_name = collection_name
        self.chroma_db = chromadb.PersistentClient(path=persists_dir)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(f"Gemini api key not found in .env file")

        self.embed_model = GoogleGenerativeAIEmbeddings(
            model = "models/gemini-embedding-001",
            google_api_key = api_key,
        )
        self.collection = self.chroma_db.get_or_create_collection(name= self.collection_name)

    def add_chunks(self, chunks: List[DocumentChunk], batch_size: int = 50, delayed_seconds: float =35.0):
        """Embeds and indexes chunks into chromadb."""

        if not chunks:
            return

        valid_chunks = [
            c for c in chunks
            if isinstance(c.content, str) and c.content.strip()
        ]

        if not valid_chunks:
            return
        print(f"Total chunks:{len(valid_chunks)}")
        existing_data = self.collection.get(include=[])
        existing_ids = set(existing_data["ids"])
        new_chunks = [c for c in valid_chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            print("All chunks are already stored in ChromaDB. Skipping Embedding")
            return

        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]
            ids = [c.chunk_id for c in batch]
            documents = [c.content for c in batch]
            print(c.content for c in batch)
            metadatas = [
                {
                    "doc_name": c.doc_name,
                    "section": c.section,
                    "page_number": c.page_number
                }
                for c in batch
            ]
            print(f"Embedding {len(batch)} chunks")
            print(f"Total New Chunks: {len(new_chunks)}")
            print(f"Chunks left for embedd: {len(new_chunks) - i}")
            embeddings = self.embed_model.embed_documents(documents)
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

            if i + batch_size < len(new_chunks):
                print("Embedded and waiting...")
                # time.sleep(delayed_seconds)

        return


    def query(self, query_text: str, top_k: int = 5):
        """Queries the vector store for relevant chunks."""
        if not query_text:
            return []

        query_embedding = self.embed_model.embed_query(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results

if __name__ == "__main__":
    test_file = os.path.join("data", "raw_file", "October Magazine 2026.pdf")
    chunks = load_and_chunk_pdf()
    vector_store = VectorStore()
    vector_store.add_chunks(chunks)

