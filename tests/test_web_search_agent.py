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

    agent = WebSearchAgent(search_provider=fake_provider, max_results=2)

    results = agent.search("latest AI agents")

    assert len(results) == 1
    assert results[0].agent_name == "web_search"
    assert results[0].title == "AI agents update"
    assert results[0].snippet == "AI agent systems are gaining new planning tools."
    assert results[0].url == "https://example.com/ai-agents"
    assert results[0].source_type == "web_search"


def test_clean_search_query_removes_search_command_words() -> None:
    assert clean_search_query("Search the latest news about AI agents.") == "latest news AI agents"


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

    agent = WebSearchAgent(search_provider=fake_provider, max_results=5)

    results = agent.search("Search the latest news about AI agents.")

    assert len(results) == 1
    assert results[0].title == "AI agents reshape enterprise software"
    assert results[0].url == "https://example.com/ai-agents-news"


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

    agent = WebSearchAgent(search_provider=fake_provider)

    results = agent.search("Search the latest news about AI agents.")

    assert len(results) == 1
    assert results[0].error == "No usable web search results after filtering."
    assert results[0].sources == []


def test_web_search_agent_returns_error_result_on_failure() -> None:
    def failing_provider(query: str, max_results: int):
        raise RuntimeError("provider unavailable")

    agent = WebSearchAgent(search_provider=failing_provider)

    results = agent.search("latest AI agents")

    assert len(results) == 1
    assert results[0].agent_name == "web_search"
    assert results[0].source_type == "web_search"
    assert results[0].error == "provider unavailable"
