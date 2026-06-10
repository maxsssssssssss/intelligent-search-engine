from backend.schemas import RoutingResult


def route_query(query: str) -> RoutingResult:
    normalized_query = query.lower()

    if any(term in normalized_query for term in ("weather", "temperature", "forecast")):
        return RoutingResult(
            selected_agents=["weather"],
            confidence=0.8,
            reason="Mock keyword routing matched a weather-related query.",
        )

    if any(term in normalized_query for term in ("stock", "price", "finance", "market")):
        return RoutingResult(
            selected_agents=["finance"],
            confidence=0.8,
            reason="Mock keyword routing matched a finance-related query.",
        )

    return RoutingResult(
        selected_agents=["local_rag"],
        confidence=0.6,
        reason="Mock fallback routing selected local_rag.",
    )
