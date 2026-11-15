from pathlib import Path
from typing import List, Dict

from flashrank import Ranker, RerankRequest
from src.vector_store import VectorStore
from src.bm25_index import BM25SearchIndex


class HybridRetriever:
    def __init__(self, dense_store: VectorStore, bm25_index: BM25SearchIndex):
        self.dense_store = dense_store
        self.bm25_index = bm25_index
        self.ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir="data/models")

    def _reciprocal_rank_fusion(
            self,
            dense_results: List[Dict],
            sparse_results: List[Dict],
            k: int = 60
    ) -> List[Dict]:
        """Merges two ranked list into standard Reciprocal Rank Fusion (RAF)."""
        rrf_scores: Dict[str, float] = {}
        chunk_data_map: Dict[str, Dict] = {}

        for rank, item in enumerate(dense_results, start=1):
            c_id = item["chunk_id"]
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (k + rank))
            if c_id not in chunk_data_map:
                chunk_data_map[c_id] = item

        for rank, item in enumerate(sparse_results, start=1):
            c_id = item["chunk_id"]
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (k + rank))
            if c_id not in chunk_data_map:
                chunk_data_map[c_id] = item

        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        fused_candidates = []
        for cid in sorted_ids:
            record = chunk_data_map[cid].copy()
            record["text"] = record.get("text", record.get("content", ""))
            record["rrf_score"] = rrf_scores[cid]
            fused_candidates.append(record)

        return fused_candidates

    def retrieve(
            self,
            query: str,
            where: dict = None,
            dense_top_k: int = 60,
            sparse_top_k: int = 60,
            final_top_k: int = 5
    ) -> List[Dict]:
        """Hybrid search pipeline Dense + Sparse -> RRF fusion -> Cross Encoder Rerank"""

        dense_results = self.dense_store.query(query, doc_name=where, top_k=dense_top_k)
        if dense_results:
            dense_hits = [
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata or {},
                }
                for chunk_id, text, metadata in zip(
                    dense_results["ids"][0],
                    dense_results["documents"][0],
                    dense_results["metadatas"][0],
                )
            ]
        else:
            dense_hits = []
        sparse_hits = self.bm25_index.search(query, top_k=sparse_top_k)

        fused_candidates = self._reciprocal_rank_fusion(dense_hits, sparse_hits, k=60)
        # print(f"Fused candidates: {fused_candidates}")
        passages = [
                    {
                        "id": item["chunk_id"],
                        "text": item["text"],
                        "meta": item["metadata"]
        
                    } for item in fused_candidates
                ]

        # Cross-encoder reranking
        rerank_request = RerankRequest(query=query, passages=passages)
        reranked_results = self.ranker.rerank(rerank_request)

        final_results = []
        for item in reranked_results[:final_top_k]:
            final_results.append({
                "chunk_id": item["id"],
                "content": item["text"],
                "metadata": item.get("meta", {}),
                "relevance_score": float(item["score"])
            })

        return final_results

def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    dense_store = VectorStore(persists_dir=str(data_dir / "chroma_db"))
    bm25_index = BM25SearchIndex(index_path=str(data_dir / "bm25_index.pkl"))
    bm25_index.load()

    retriever = HybridRetriever(dense_store, bm25_index)
    query = "Sengol"
    results = retriever.retrieve(query)

    print(f"Search results for {query!r}:")
    for result in results:
        print(result)


if __name__ == "__main__":
    main()