from backend.agents.router_agent import route_query


def test_local_document_query_routes_to_local_rag() -> None:
    result = route_query("Summarize my uploaded notes")

    assert result.selected_sources == ["local_rag"]
    assert result.routing_mode == "single"
    assert result.fallback_source == "web_search"
    assert result.confidence > 0.5


def test_weather_query_routes_to_weather() -> None:
    result = route_query("Will it rain tomorrow? Give me the weather forecast.")

    assert result.selected_sources == ["weather"]
    assert result.required_params["location"] is None


def test_finance_query_routes_to_finance() -> None:
    result = route_query("What is Apple's stock price and market cap?")

    assert result.selected_sources == ["finance"]
    assert result.required_params["ticker"] is None


def test_navigation_query_routes_to_navigation() -> None:
    result = route_query("Give me driving directions and distance to the airport")

    assert result.selected_sources == ["navigation"]
    assert result.required_params["origin"] is None
    assert result.required_params["destination"] is None


def test_maps_query_routes_to_maps() -> None:
    result = route_query("Find restaurants near Princeton")

    assert result.selected_sources == ["maps"]
    assert result.required_params["location"] is None


def test_image_query_routes_to_image_search() -> None:
    result = route_query("Find a photo of the Golden Gate Bridge")

    assert result.selected_sources == ["image_search"]
    assert result.required_params["image_query"] is None


def test_latest_news_query_routes_to_web_search() -> None:
    result = route_query("Latest news about electric vehicles")

    assert result.selected_sources == ["web_search"]


def test_mixed_query_routes_to_hybrid_and_multiple_sources() -> None:
    result = route_query("Latest weather news according to my uploaded notes")

    assert result.routing_mode == "hybrid"
    assert "hybrid" not in result.selected_sources
    assert "hybrid" not in result.selected_agents
    assert "local_rag" in result.selected_sources
    assert "weather" in result.selected_sources
    assert "web_search" in result.selected_sources
    assert result.selected_agents == result.selected_sources


def test_low_confidence_query_uses_web_search_fallback_without_documents() -> None:
    result = route_query("explain this", indexed_documents_available=False)

    assert result.selected_sources == ["web_search"]
    assert result.routing_mode == "fallback"
    assert result.fallback_source == "web_search"
    assert result.confidence < 0.5


def test_low_confidence_query_uses_local_and_web_fallback_with_documents() -> None:
    result = route_query("explain this", indexed_documents_available=True)

    assert result.selected_sources == ["local_rag", "web_search"]
    assert result.routing_mode == "fallback"
    assert result.fallback_source == "web_search"
    assert result.confidence < 0.5


def test_hybrid_finance_web_routing_uses_concrete_sources_only() -> None:
    result = route_query("Search the latest news about Nvidia and tell me Nvidia's current stock price.")

    assert result.routing_mode == "hybrid"
    assert result.selected_sources == ["finance", "web_search"]
    assert result.selected_agents == ["finance", "web_search"]
