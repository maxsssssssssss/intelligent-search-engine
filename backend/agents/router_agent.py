import re

from backend.schemas import RoutingResult


SUPPORTED_SOURCES = {
    "local_rag",
    "web_search",
    "weather",
    "finance",
    "maps",
    "navigation",
    "image_search",
}

LOW_CONFIDENCE_THRESHOLD = 0.5

ROUTING_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "local_rag",
        (
            "uploaded file",
            "uploaded document",
            "document",
            "pdf",
            "notes",
            "local",
            "according to the file",
            "according to the document",
            "in the file",
            "from the file",
            "my file",
        ),
    ),
    (
        "weather",
        (
            "weather",
            "temperature",
            "forecast",
            "rain",
            "snow",
            "humidity",
            "wind",
        ),
    ),
    (
        "finance",
        (
            "stock",
            "share price",
            "earnings",
            "revenue",
            "market cap",
            "finance",
            "ticker",
            "nasdaq",
            "portfolio",
        ),
    ),
    (
        "navigation",
        (
            "route",
            "directions",
            "distance",
            "drive",
            "driving",
            "walk",
            "walking",
            "navigate",
        ),
    ),
    (
        "maps",
        (
            "restaurant",
            "restaurants",
            "nearby",
            "place",
            "places",
            "address",
            "location",
            "coffee shop",
            "coffee shops",
            "hospital",
            "hospitals",
            "hotel",
            "hotels",
            "where is",
        ),
    ),
    (
        "image_search",
        (
            "image",
            "photo",
            "picture",
            "pic",
            "visual",
            "show me",
        ),
    ),
    (
        "web_search",
        (
            "latest",
            "news",
            "search online",
            "current",
            "today",
            "recent",
            "on the web",
            "internet",
            "breaking",
        ),
    ),
]


def route_query(query: str, indexed_documents_available: bool = False) -> RoutingResult:
    normalized_query = _normalize(query)
    matches = _match_sources(normalized_query)

    if not matches:
        selected_sources = ["local_rag", "web_search"] if indexed_documents_available else ["web_search"]
        return RoutingResult(
            selected_sources=selected_sources,
            routing_mode="fallback",
            confidence=0.35,
            fallback_source="web_search",
            reason="No strong deterministic routing rule matched; using fallback source.",
            rewritten_query=_rewrite_query(query),
            required_params={},
        )

    selected_sources = _ordered_sources(matches)
    confidence = _confidence_for_matches(matches, normalized_query)

    if len(selected_sources) > 1:
        routing_mode = "hybrid"
        reason = f"Multiple routing intents matched: {', '.join(selected_sources)}."
    else:
        routing_mode = "single"
        reason = f"Keyword routing matched {selected_sources[0]} intent."

    fallback_source = "web_search"
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        selected_sources = ["local_rag", "web_search"] if indexed_documents_available else ["web_search"]
        routing_mode = "fallback"
        reason = "Routing confidence was low; using fallback source."

    return RoutingResult(
        selected_sources=selected_sources,
        routing_mode=routing_mode,
        confidence=confidence,
        fallback_source=fallback_source,
        reason=reason,
        rewritten_query=_rewrite_query(query),
        required_params=_required_params_for_sources(selected_sources),
    )


def _match_sources(normalized_query: str) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {}
    for source, keywords in ROUTING_RULES:
        matched_keywords = [keyword for keyword in keywords if _contains_keyword(normalized_query, keyword)]
        if matched_keywords:
            matches[source] = matched_keywords
    return matches


def _contains_keyword(normalized_query: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in normalized_query
    return re.search(rf"\b{re.escape(keyword)}\b", normalized_query) is not None


def _ordered_sources(matches: dict[str, list[str]]) -> list[str]:
    return [source for source, _keywords in ROUTING_RULES if source in matches]


def _confidence_for_matches(matches: dict[str, list[str]], normalized_query: str) -> float:
    match_count = sum(len(keywords) for keywords in matches.values())
    source_count = len(matches)
    query_length_penalty = 0.05 if len(normalized_query.split()) <= 2 else 0.0
    confidence = 0.58 + min(match_count, 4) * 0.08 + min(source_count - 1, 2) * 0.04
    return round(max(0.0, min(0.95, confidence - query_length_penalty)), 2)


def _required_params_for_sources(sources: list[str]) -> dict[str, str | None]:
    params: dict[str, str | None] = {}
    concrete_sources = [source for source in sources if source != "hybrid"]

    if "weather" in concrete_sources:
        params["location"] = None
    if "finance" in concrete_sources:
        params["ticker"] = None
    if "maps" in concrete_sources:
        params["location"] = None
    if "navigation" in concrete_sources:
        params["origin"] = None
        params["destination"] = None
    if "image_search" in concrete_sources:
        params["image_query"] = None

    return params


def _rewrite_query(query: str) -> str:
    return " ".join(query.strip().split())


def _normalize(query: str) -> str:
    return _rewrite_query(query).lower()
