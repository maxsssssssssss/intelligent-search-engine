import argparse
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from backend.rag.local_rag import LocalRAGService


RESULTS_DIR = Path("eval/results")


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum((1 / rank) if rank else 0.0 for rank in ranks) / len(ranks)


def ndcg_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    scores = []
    for rank in ranks:
        if rank is None or rank > k:
            scores.append(0.0)
        else:
            scores.append(1.0 / _log2(rank + 1))
    return sum(scores) / len(scores)


def answer_keyword_coverage(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = answer.lower()
    return sum(1 for keyword in keywords if keyword.lower() in lowered) / len(keywords)


def find_expected_rank(chunks: list[dict], expected_source_file: str | None, expected_chunk_contains: list[str]) -> int | None:
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        text = chunk.get("text", "")
        source_match = not expected_source_file or metadata.get("source_file") == expected_source_file
        content_match = not expected_chunk_contains or any(expected.lower() in text.lower() for expected in expected_chunk_contains)
        if source_match and content_match:
            return index
    return None


def run_eval(cases: list[dict]) -> tuple[list[dict], dict]:
    service = LocalRAGService()
    results = []

    for case in cases:
        started_at = perf_counter()
        response = service.search(case["query"])
        latency_ms = round((perf_counter() - started_at) * 1000, 2)
        chunks = response.get("retrieved_chunks", [])
        rank = find_expected_rank(
            chunks,
            case.get("expected_source_file"),
            case.get("expected_chunk_contains", []),
        )
        coverage = answer_keyword_coverage(response.get("answer", ""), case.get("expected_answer_keywords", []))
        retrieval_metadata = response.get("retrieval_metadata", {})
        results.append(
            {
                "query": case["query"],
                "expected_rank": rank,
                "answer_keyword_coverage": coverage,
                "latency_ms": latency_ms,
                "reranker_used": retrieval_metadata.get("reranker_used", False),
                "retrieval_mode": retrieval_metadata.get("retrieval_mode", ""),
                "subtopic_coverage": _subtopic_coverage(retrieval_metadata),
                "false_unavailable_count": _false_unavailable_count(response.get("answer", "")),
                "evidence_chunk_count": retrieval_metadata.get("evidence_chunk_count", len(response.get("evidence_chunks", []))),
                "coverage_chunk_count": retrieval_metadata.get("coverage_chunk_count", len(response.get("coverage_chunks", []))),
                "dynamic_top_k_used": retrieval_metadata.get("dynamic_top_k_used", False),
                "final_chunk_count": len(chunks),
            }
        )

    ranks = [result["expected_rank"] for result in results]
    summary = {
        "case_count": len(results),
        "recall_at_3": recall_at_k(ranks, 3),
        "recall_at_5": recall_at_k(ranks, 5),
        "mrr": mrr(ranks),
        "ndcg_at_5": ndcg_at_k(ranks, 5),
        "answer_keyword_coverage": mean([result["answer_keyword_coverage"] for result in results]) if results else 0.0,
        "average_latency_ms": mean([result["latency_ms"] for result in results]) if results else 0.0,
        "reranker_used_rate": mean([1.0 if result["reranker_used"] else 0.0 for result in results]) if results else 0.0,
        "retrieval_mode": results[0]["retrieval_mode"] if results else "",
        "chunk_profile": os.getenv("RAG_CHUNK_PROFILE", ""),
        "subtopic_coverage": mean([result["subtopic_coverage"] for result in results]) if results else 0.0,
        "false_unavailable_count": sum(result["false_unavailable_count"] for result in results),
        "average_evidence_chunk_count": mean([result["evidence_chunk_count"] for result in results]) if results else 0.0,
        "average_coverage_chunk_count": mean([result["coverage_chunk_count"] for result in results]) if results else 0.0,
        "dynamic_top_k_used_rate": mean([1.0 if result["dynamic_top_k_used"] else 0.0 for result in results]) if results else 0.0,
    }
    return results, summary


def write_outputs(results: list[dict], summary: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "latest_rag_results.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "latest_rag_summary.md").write_text(_summary_markdown(summary), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Local RAG retrieval evaluation.")
    parser.add_argument("--queries", default="eval/rag_test_queries.json")
    parser.add_argument("--chunk-profile")
    parser.add_argument("--retrieval-mode")
    parser.add_argument("--use-reranker", choices=["true", "false"])
    args = parser.parse_args()

    if args.chunk_profile:
        os.environ["RAG_CHUNK_PROFILE"] = args.chunk_profile
    if args.retrieval_mode:
        os.environ["RAG_RETRIEVAL_MODE"] = args.retrieval_mode
    if args.use_reranker:
        os.environ["RAG_USE_RERANKER"] = args.use_reranker

    cases = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    results, summary = run_eval(cases)
    write_outputs(results, summary)
    print(_summary_markdown(summary))


def _summary_markdown(summary: dict) -> str:
    return "\n".join(
        [
            "# RAG Evaluation Summary",
            "",
            f"- Cases: {summary.get('case_count', 0)}",
            f"- Recall@3: {summary.get('recall_at_3', 0.0):.3f}",
            f"- Recall@5: {summary.get('recall_at_5', 0.0):.3f}",
            f"- MRR: {summary.get('mrr', 0.0):.3f}",
            f"- NDCG@5: {summary.get('ndcg_at_5', 0.0):.3f}",
            f"- Answer keyword coverage: {summary.get('answer_keyword_coverage', 0.0):.3f}",
            f"- Average latency ms: {summary.get('average_latency_ms', 0.0):.2f}",
            f"- Reranker used rate: {summary.get('reranker_used_rate', 0.0):.3f}",
            f"- Retrieval mode: {summary.get('retrieval_mode', '')}",
            f"- Chunk profile: {summary.get('chunk_profile', '')}",
            f"- Subtopic coverage: {summary.get('subtopic_coverage', 0.0):.3f}",
            f"- False unavailable count: {summary.get('false_unavailable_count', 0)}",
            f"- Average evidence chunks: {summary.get('average_evidence_chunk_count', 0.0):.2f}",
            f"- Average coverage chunks: {summary.get('average_coverage_chunk_count', 0.0):.2f}",
            f"- Dynamic top-k used rate: {summary.get('dynamic_top_k_used_rate', 0.0):.3f}",
            "",
        ]
    )


def _subtopic_coverage(metadata: dict) -> float:
    required = metadata.get("required_subtopics") or []
    covered = metadata.get("covered_subtopics") or []
    if not required:
        return 1.0
    return len(set(covered) & set(required)) / len(required)


def _false_unavailable_count(answer: str) -> int:
    lowered = answer.lower()
    phrases = ["unavailable", "not provided", "no evidence", "no other specifications"]
    return sum(lowered.count(phrase) for phrase in phrases)


def _log2(value: float) -> float:
    import math

    return math.log(value, 2)


if __name__ == "__main__":
    main()
