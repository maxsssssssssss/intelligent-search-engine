from backend.agents.web_search_agent import WebSearchAgent, clean_search_query


def test_web_search_agent_returns_normalized_results() -> None:
    def fake_provider(query: str, max_results: int):
        assert query == "latest AI agents"
        assert max_results == 2
        return [
            {
                "title": "AI agents update",
                "body": "AI agent systems are gaining new planning tools.",
                "href": "https://example.com/ai-agents",
            }
        ]

    agent = WebSearchAgent(search_provider=fake_provider, rss_provider=lambda query, max_results: [], max_results=2)

    results = agent.search("latest AI agents")

    assert len(results) == 1
    assert results[0].agent_name == "web_search"
    assert results[0].title == "AI agents update"
    assert results[0].snippet == "AI agent systems are gaining new planning tools."
    assert results[0].url == "https://example.com/ai-agents"
    assert results[0].source_type == "web_search"


def test_clean_search_query_removes_search_command_words() -> None:
    assert clean_search_query("Search the latest news about AI agents.") == "latest news AI agents"


def test_clean_search_query_extracts_web_part_from_hybrid_finance_query() -> None:
    assert (
        clean_search_query("Search the latest news about Nvidia and tell me Nvidia's current stock price.")
        == "latest news Nvidia"
    )
    assert (
        clean_search_query("Search recent news about Apple and get Apple's stock price.")
        == "recent news Apple"
    )


def test_web_search_agent_filters_search_engine_homepages() -> None:
    def fake_provider(query: str, max_results: int):
        assert query == "latest news AI agents"
        return [
            {
                "title": "Google",
                "body": "Search the world's information, including webpages, images, videos and more.",
                "href": "https://www.google.com/",
            },
            {
                "title": "Microsoft Bing",
                "body": "Search the web with Microsoft Bing.",
                "href": "https://www.bing.com/",
            },
            {
                "title": "Yahoo Search",
                "body": "The search engine that helps you find exactly what you're looking for.",
                "href": "https://search.yahoo.com/",
            },
            {
                "title": "AI agents reshape enterprise software",
                "body": "Recent reporting says AI agents are being added to enterprise workflows and developer tools.",
                "href": "https://example.com/ai-agents-news",
            },
        ]

    agent = WebSearchAgent(search_provider=fake_provider, rss_provider=lambda query, max_results: [], max_results=5)

    results = agent.search("Search the latest news about AI agents.")

    assert len(results) == 1
    assert results[0].title == "AI agents reshape enterprise software"
    assert results[0].url == "https://example.com/ai-agents-news"


def test_web_search_agent_keeps_valid_nvidia_news_results() -> None:
    def fake_provider(query: str, max_results: int):
        assert query == "latest news Nvidia"
        return [
            {
                "title": "Nvidia announces new AI chip roadmap",
                "body": "The company detailed updates for AI accelerators and data center demand.",
                "href": "https://example.com/nvidia-ai-chip-news",
            },
            {
                "title": "Market update",
                "body": "Analysts discussed semiconductor demand without repeating every query word.",
                "href": "https://example.com/market-update",
            },
        ]

    agent = WebSearchAgent(
        search_provider=fake_provider,
        news_provider=lambda query, max_results: [],
        rss_provider=lambda query, max_results: [],
        max_results=3,
    )

    results = agent.search("Search the latest news about Nvidia and tell me Nvidia's current stock price.")

    assert len(results) == 1
    assert results[0].title == "Nvidia announces new AI chip roadmap"
    assert results[0].metadata["original_query"] == "Search the latest news about Nvidia and tell me Nvidia's current stock price."
    assert results[0].metadata["cleaned_query"] == "latest news Nvidia"
    assert results[0].metadata["raw_result_count"] == 2
    assert results[0].metadata["filtered_result_count"] == 1
    assert results[0].metadata["provider_used"] == "duckduckgo_text"


def test_web_search_agent_tries_duckduckgo_news_when_rss_and_text_have_no_usable_results() -> None:
    provider_calls = []

    def empty_text_provider(query: str, max_results: int):
        provider_calls.append(("text", query))
        return []

    def news_provider(query: str, max_results: int):
        provider_calls.append(("news", query))
        return [
            {
                "title": "Nvidia news: AI demand remains strong",
                "body": "Recent coverage says Nvidia continues to benefit from demand for AI infrastructure.",
                "url": "https://example.com/nvidia-news",
            }
        ]

    agent = WebSearchAgent(
        search_provider=empty_text_provider,
        news_provider=news_provider,
        rss_provider=lambda query, max_results: provider_calls.append(("rss", query)) or [],
        max_results=3,
    )

    results = agent.search("Search the latest news about Nvidia and tell me Nvidia's current stock price.")

    assert provider_calls == [
        ("rss", "latest news Nvidia"),
        ("news", "latest news Nvidia"),
    ]
    assert len(results) == 1
    assert results[0].url == "https://example.com/nvidia-news"
    assert results[0].metadata["provider_used"] == "duckduckgo_news"
    assert results[0].metadata["provider_attempts"] == "google_news_rss,duckduckgo_news,duckduckgo_text,duckduckgo_text_simplified"
    assert results[0].metadata["fallback_used"] is True


def test_web_search_agent_tries_rss_fallback_for_news_queries() -> None:
    provider_calls = []

    def rss_provider(query: str, max_results: int):
        provider_calls.append(("rss", query))
        return [
            {
                "title": "Nvidia expands AI infrastructure partnerships",
                "body": "Recent news coverage says Nvidia announced new AI infrastructure partnerships.",
                "href": "https://news.example.com/nvidia-ai",
            }
        ]

    agent = WebSearchAgent(
        search_provider=lambda query, max_results: provider_calls.append(("text", query)) or [],
        news_provider=lambda query, max_results: [],
        rss_provider=rss_provider,
        max_results=3,
    )

    results = agent.search("Search the latest news about Nvidia.")

    assert provider_calls == [
        ("rss", "latest news Nvidia"),
    ]
    assert len(results) == 1
    assert results[0].url == "https://news.example.com/nvidia-ai"
    assert results[0].metadata["provider_used"] == "google_news_rss"


def test_web_search_agent_provider_timeout_falls_back_to_next_provider() -> None:
    provider_calls = []

    def timed_out_rss(query: str, max_results: int):
        provider_calls.append(("rss", query))
        raise TimeoutError("rss timeout")

    def news_provider(query: str, max_results: int):
        provider_calls.append(("news", query))
        return [
            {
                "title": "AI agents update",
                "body": "AI agents are being adopted in enterprise workflows.",
                "href": "https://example.com/ai-agents",
            }
        ]

    agent = WebSearchAgent(
        search_provider=lambda query, max_results: provider_calls.append(("text", query)) or [],
        news_provider=news_provider,
        rss_provider=timed_out_rss,
    )

    results = agent.search("Search the latest news about AI agents.")

    assert provider_calls == [
        ("rss", "latest news AI agents"),
        ("news", "latest news AI agents"),
    ]
    assert results[0].url == "https://example.com/ai-agents"
    assert "google_news_rss: rss timeout" in results[0].metadata["provider_errors"]
    assert results[0].metadata["provider_attempts"] == "google_news_rss,duckduckgo_news,duckduckgo_text,duckduckgo_text_simplified"


def test_web_search_agent_accepts_short_provider_timeout() -> None:
    agent = WebSearchAgent(
        search_provider=lambda query, max_results: [],
        news_provider=lambda query, max_results: [],
        rss_provider=lambda query, max_results: [],
    )

    results = agent.search("Search the latest news about Nvidia.")

    assert agent.provider_timeout_seconds == 2
    assert results[0].error == "No usable web search results after filtering."


def test_web_search_agent_returns_failure_when_all_results_are_filtered() -> None:
    def fake_provider(query: str, max_results: int):
        return [
            {
                "title": "Google",
                "body": "Search the world's information.",
                "href": "https://google.com/",
            },
            {
                "title": "Unrelated page",
                "body": "Short.",
                "href": "https://example.com/unrelated",
            },
        ]

    agent = WebSearchAgent(
        search_provider=fake_provider,
        news_provider=lambda query, max_results: [],
        rss_provider=lambda query, max_results: [],
    )

    results = agent.search("Search the latest news about AI agents.")

    assert len(results) == 1
    assert results[0].error == "No usable web search results after filtering."
    assert results[0].sources == []
    assert results[0].metadata["filtered_result_count"] == 0


def test_web_search_agent_returns_error_result_on_failure() -> None:
    def failing_provider(query: str, max_results: int):
        raise RuntimeError("provider unavailable")

    agent = WebSearchAgent(
        search_provider=failing_provider,
        news_provider=failing_provider,
        rss_provider=failing_provider,
    )

    results = agent.search("latest AI agents")

    assert len(results) == 1
    assert results[0].agent_name == "web_search"
    assert results[0].source_type == "web_search"
    assert results[0].error == "provider unavailable"
    assert results[0].status == "unavailable"
    assert results[0].metadata["provider_attempts"] == "google_news_rss,duckduckgo_news,duckduckgo_text,duckduckgo_text_simplified"
