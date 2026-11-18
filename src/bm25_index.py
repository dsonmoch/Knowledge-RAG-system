import os
import re
from pathlib import Path
from typing import List, Dict
from rank_bm25 import BM25Okapi

import pickle
from src.ingest import DocumentChunk, load_and_chunk_pdf


class _IndexUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "ingest" and name == "DocumentChunk":
            return DocumentChunk
        return super().find_class(module, name)


class BM25SearchIndex:
    def __init__(self, index_path: str = "data/bm25_index.pkl", auto_load: bool = False):
        self.corpus_chunks: List[DocumentChunk] = []
        self.index_path = index_path
        self.bm25: BM25Okapi | None = None
        self.chunk_lookup: Dict[str, DocumentChunk] = {}

        if auto_load and os.path.exists(self.index_path):
            self.load()


    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple lowercase word + panctuation tokenizer preserving hypens"""
        return re.findall(r'[a-zA-Z0-9_\-]+', text.lower())

    def build_and_save(self, chunks: List[DocumentChunk]):
        """Builds in-memory BM25 index over the chunks."""

        if not chunks:
            self.corpus_chunks = []
            self.chunk_lookup = {}
            self.bm25 = None
            return
        existing_ids = {c.chunk_id for c in self.corpus_chunks}

        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            print("All chunks are already stored in Bm25. Skipping Embedding")
            return

        self.corpus_chunks.extend(new_chunks)
        self.chunk_lookup = {c.chunk_id: c for c in self.corpus_chunks}

        tokenize_corpus = [self._tokenize(c.content) for c in self.corpus_chunks]
        self.bm25 = BM25Okapi(tokenize_corpus)

        dir_name = os.path.dirname(self.index_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({"chunks": self.corpus_chunks, "model": self.bm25}, f)

    def load(self):
        """Loads pre-computed index instantly on server startup."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"No index found at {self.index_path}")
        with open(self.index_path, "rb") as f:
            data = _IndexUnpickler(f).load()
            self.corpus_chunks = data["chunks"]
            self.chunk_lookup = {chunk.chunk_id: chunk for chunk in self.corpus_chunks}
            self.bm25 = data["model"]
    
    def search(self, query: str, top_k: int = 60) -> List[DocumentChunk]:
        """Performs sparse keyword matching with BM25."""
        if not self.bm25 or not self.corpus_chunks:
            return []
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked_indices[:top_k]:
            score = scores[idx]
            if score <= 0.0:
                continue

            chunk = self.corpus_chunks[idx]
            results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "metadata": {
                    "doc_name": chunk.doc_name,
                    "section": chunk.section,
                    "page_number": chunk.page_number
                },
                "score": float(score)
            })

            if len(results) >= top_k:
                break
        return results
        

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    # pdf_path = project_root / "data" / "raw_file" / "October Magazine 2026.pdf"
    chunks = load_and_chunk_pdf()

    index_path = project_root / "data" / "bm25_index.pkl"
    search_index = BM25SearchIndex(index_path=str(index_path))
    
    search_index.build_and_save(chunks)
    search_index.load()
    
    
    # print(existing_ids)
    # query = "What is sengol"
    
    # print(f"Search results for {query!r}:")
    # print(search_index.search(query, top_k=5))

