import json
import re
import time
from pathlib import Path
from src.tools import KnowledgeRAGService


def _normalize_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _is_chunk_relevant(chunk: dict, expected_doc: str | None, expected_keywords: list[str]) -> bool:
    doc_name = chunk.get("metadata", {}).get("doc_name")
    if expected_doc and doc_name != expected_doc:
        return False

    norm_content = _normalize_text(chunk.get("content", ""))
    if not expected_keywords:
        return True

    matches = sum(1 for kw in expected_keywords if _normalize_text(kw) in norm_content)
    return matches >= max(1, len(expected_keywords) // 2)


def run_evaluation(
    dataset_path: str = "evals/golden_dataset.json",
    top_k: int = 5,
) -> None:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found at {dataset_path}")

    dataset = json.loads(path.read_text(encoding="utf-8"))
    generator = KnowledgeRAGService.get_instance()
    retriever = generator.retriever

    answerable_total = 0
    hits_at_k = 0
    reciprocal_ranks = []

    unanswerable_total = 0
    abstention_correct = 0

    total_citations = 0
    verified_citations = 0
    latencies = []

    print(f"Running evaluation on {len(dataset)} test cases (top_k={top_k})...\n")

    for item in dataset:
        qid = item["id"]
        query = item["query"]
        expected_answerable = item["expected_answerable"]
        expected_keywords = item.get("expected_keywords", [])
        expected_doc = item.get("expected_doc")

        start_time = time.perf_counter()

        # 1. Retrieval Evaluation
        retrieved_chunks = retriever.retrieve(query, final_top_k=top_k)
        chunk_map = {
            c["chunk_id"]: _normalize_text(c.get("content", ""))
            for c in retrieved_chunks
        }

        if expected_answerable:
            answerable_total += 1
            first_hit_rank = None
            for rank, chunk in enumerate(retrieved_chunks, start=1):
                if _is_chunk_relevant(chunk, expected_doc, expected_keywords):
                    first_hit_rank = rank
                    break

            if first_hit_rank is not None:
                hits_at_k += 1
                reciprocal_ranks.append(1.0 / first_hit_rank)
            else:
                reciprocal_ranks.append(0.0)

        # 2. Generation & Deterministic Quote Verification
        answer = generator.answer_query(query, top_k=top_k)
        elapsed = time.perf_counter() - start_time
        latencies.append(elapsed)

        if not expected_answerable:
            unanswerable_total += 1
            if not answer.has_sufficient_context:
                abstention_correct += 1
            status = "PASS (Abstained)" if not answer.has_sufficient_context else "FAIL (Hallucinated)"
        else:
            case_citations_valid = True
            for cit in answer.citations:
                total_citations += 1
                norm_quote = _normalize_text(cit.verbatim_quote)
                if cit.chunk_id in chunk_map and norm_quote and norm_quote in chunk_map[cit.chunk_id]:
                    verified_citations += 1
                else:
                    case_citations_valid = False

            status = "PASS" if (answer.has_sufficient_context and case_citations_valid and answer.citations) else "WARN"

        print(f"[{qid}] {status} | {elapsed:.2f}s | {query[:65]}")

    hit_rate = (hits_at_k / answerable_total * 100) if answerable_total else 0.0
    mrr = (sum(reciprocal_ranks) / answerable_total) if answerable_total else 0.0
    citation_precision = (verified_citations / total_citations * 100) if total_citations else 0.0
    abstention_acc = (abstention_correct / unanswerable_total * 100) if unanswerable_total else 0.0
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0

    print("\n" + "=" * 55)
    print("RAG BENCHMARK SUMMARY")
    print("=" * 55)
    print(f"Hit Rate@{top_k} (Answerable):       {hit_rate:.1f}% ({hits_at_k}/{answerable_total})")
    print(f"MRR@{top_k}:                           {mrr:.3f}")
    print(f"Deterministic Quote Pass Rate: {citation_precision:.1f}% ({verified_citations}/{total_citations})")
    print(f"Unanswerable Abstention Acc:   {abstention_acc:.1f}% ({abstention_correct}/{unanswerable_total})")
    print(f"Average End-to-End Latency:    {avg_latency:.2f}s")
    print("=" * 55)


if __name__ == "__main__":
    run_evaluation()