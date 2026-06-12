import json

from eval import run_rag_eval
from eval.run_rag_eval import answer_keyword_coverage, find_expected_rank, mrr, ndcg_at_k, recall_at_k


def test_rag_eval_metric_functions() -> None:
    ranks = [1, 3, None]

    assert recall_at_k(ranks, 3) == 2 / 3
    assert recall_at_k(ranks, 5) == 2 / 3
    assert round(mrr(ranks), 3) == 0.444
    assert ndcg_at_k(ranks, 5) > 0


def test_answer_keyword_coverage() -> None:
    assert answer_keyword_coverage("Local RAG retrieves chunks.", ["Local RAG", "chunks"]) == 1.0
    assert answer_keyword_coverage("Local RAG retrieves chunks.", ["Local RAG", "router"]) == 0.5


def test_find_expected_rank_uses_source_and_chunk_content() -> None:
    chunks = [
        {"text": "Unrelated text", "metadata": {"source_file": "a.txt"}},
        {"text": "The Router Agent selects sources.", "metadata": {"source_file": "sample.txt"}},
    ]

    assert find_expected_rank(chunks, "sample.txt", ["Router Agent"]) == 2
    assert find_expected_rank(chunks, "missing.txt", ["Router Agent"]) is None


def test_rag_eval_accepts_semantic_profile_args(monkeypatch, tmp_path) -> None:
    queries_path = tmp_path / "queries.json"
    queries_path.write_text(
        json.dumps(
            [
                {
                    "query": "What does the Router Agent do?",
                    "expected_source_file": "sample.txt",
                    "expected_chunk_contains": ["Router Agent"],
                    "expected_answer_keywords": ["Router"],
                }
            ]
        ),
        encoding="utf-8",
    )

    class FakeLocalRAGService:
        def search(self, query: str) -> dict:
            return {
                "answer": "The Router Agent selects sources.",
                "retrieved_chunks": [
                    {
                        "text": "The Router Agent selects sources.",
                        "metadata": {"source_file": "sample.txt"},
                    }
                ],
                "retrieval_metadata": {
                    "reranker_used": True,
                    "retrieval_mode": "hybrid",
                    "required_subtopics": ["Router"],
                    "covered_subtopics": ["Router"],
                    "evidence_chunk_count": 2,
                    "coverage_chunk_count": 1,
                    "dynamic_top_k_used": True,
                },
            }

    monkeypatch.setattr(run_rag_eval, "LocalRAGService", FakeLocalRAGService)
    monkeypatch.setattr(run_rag_eval, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_rag_eval.py",
            "--queries",
            str(queries_path),
            "--chunk-profile",
            "semantic_similarity",
            "--retrieval-mode",
            "hybrid",
            "--use-reranker",
            "true",
        ],
    )

    run_rag_eval.main()

    summary = json.loads((tmp_path / "results" / "latest_rag_results.json").read_text(encoding="utf-8"))["summary"]
    assert summary["chunk_profile"] == "semantic_similarity"
    assert summary["retrieval_mode"] == "hybrid"
    assert summary["recall_at_5"] == 1.0
    assert summary["subtopic_coverage"] == 1.0
    assert summary["average_evidence_chunk_count"] == 2
    assert summary["average_coverage_chunk_count"] == 1
    assert summary["dynamic_top_k_used_rate"] == 1.0
