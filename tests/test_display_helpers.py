from frontend.display_helpers import agent_trace_rows, shorten_cache_key, source_rows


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
                "latency_ms": 1.2,
                "result_count": 3,
            }
        ]
    )

    assert rows[0]["Cache key"] == "abcdef1234..."
    assert rows[0]["Cache hit"] is True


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
