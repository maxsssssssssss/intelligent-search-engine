from frontend.display_helpers import agent_trace_rows, query_plan_rows, safe_markdown_answer, shorten_cache_key, source_rows


def test_shorten_cache_key_keeps_raw_json_free_to_hold_full_key() -> None:
    assert shorten_cache_key("1234567890abcdef") == "1234567890..."
    assert shorten_cache_key("") == ""


def test_agent_trace_rows_show_short_cache_key() -> None:
    rows = agent_trace_rows(
        [
            {
                "agent_name": "web_search",
                "status": "success",
                "cache_hit": True,
                "cache_key": "abcdef1234567890",
                "provider_used": "google_news_rss",
                "provider_attempts": "google_news_rss,duckduckgo_news",
                "fallback_used": False,
                "used_coordinate_resolver": False,
                "normalized_query": "latest news Nvidia",
                "indexed_document_count": 2,
                "source_filenames": ["demo.txt"],
                "persisted_local_store": True,
                "chunk_profile": "sentence_500_50",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "collection_name": "local_rag_all_minilm_l6_v2_sentence_500_50",
                "retrieval_mode": "hybrid",
                "reranker_used": True,
                "final_top_k": 5,
                "required_subtopics": ["Phase I", "Phase II"],
                "covered_subtopics": ["Phase I"],
                "missing_subtopics": ["Phase II"],
                "coverage_retrieval_used": True,
                "expanded_context_used": True,
                "section_context_used": True,
                "rag_coverage_guard_applied": True,
                "rag_appended_subtopics": ["Phase II"],
                "dynamic_top_k_used": True,
                "evidence_chunk_count": 8,
                "coverage_chunk_count": 3,
                "false_unavailable_repaired": True,
                "false_unavailable_subtopics": ["Phase II"],
                "duplicate_source_groups": ["sample.txt, sample-17aa0b96.txt"],
                "failure_reason": "",
                "latency_ms": 1.2,
                "result_count": 3,
            }
        ]
    )

    assert rows[0]["Cache key"] == "abcdef1234..."
    assert rows[0]["Cache hit"] is True
    assert rows[0]["Provider"] == "google_news_rss"
    assert rows[0]["Provider attempts"] == "google_news_rss,duckduckgo_news"
    assert rows[0]["Coordinate resolver"] is False
    assert rows[0]["Normalized query"] == "latest news Nvidia"
    assert rows[0]["Indexed docs"] == 2
    assert rows[0]["Source files"] == "demo.txt"
    assert rows[0]["Persisted store"] is True
    assert rows[0]["Chunk profile"] == "sentence_500_50"
    assert rows[0]["Retrieval mode"] == "hybrid"
    assert rows[0]["Reranker used"] is True
    assert rows[0]["Required subtopics"] == "Phase I, Phase II"
    assert rows[0]["Missing subtopics"] == "Phase II"
    assert rows[0]["Coverage retrieval"] is True
    assert rows[0]["Expanded context"] is True
    assert rows[0]["RAG guard"] is True
    assert rows[0]["Dynamic top K"] is True
    assert rows[0]["Evidence chunks"] == 8
    assert rows[0]["Coverage chunks"] == 3
    assert rows[0]["False unavailable repaired"] is True
    assert rows[0]["False unavailable subtopics"] == "Phase II"
    assert "sample-17aa0b96.txt" in rows[0]["Duplicate sources"]


def test_query_plan_rows_format_agent_tasks() -> None:
    rows = query_plan_rows(
        {
            "agent_tasks": [
                {
                    "agent_name": "finance",
                    "normalized_query": "NVDA stock price",
                    "parameters": {"ticker": "NVDA"},
                    "required": True,
                    "priority": 2,
                }
            ]
        }
    )

    assert rows == [
        {
            "Agent": "finance",
            "Normalized query": "NVDA stock price",
            "Parameters": {"ticker": "NVDA"},
            "Required": True,
            "Priority": 2,
        }
    ]


def test_source_rows_use_agent_result_titles_and_urls() -> None:
    rows = source_rows(
        ["https://example.com/article"],
        [
            {
                "source_type": "web_search",
                "title": "Nvidia news article",
                "url": "https://example.com/article",
            }
        ],
    )

    assert rows == [
        {
            "Label": "Nvidia news article",
            "Type": "web_search",
            "URL": "https://example.com/article",
        }
    ]


def test_safe_markdown_answer_escapes_currency_dollars_only() -> None:
    rendered = safe_markdown_answer("**Value** is $1.55B and [source](https://example.com).")

    assert rendered == r"**Value** is \$1.55B and [source](https://example.com)."
